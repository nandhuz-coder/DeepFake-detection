import torch
import torch.nn as nn
import torch.nn.functional as F

from AI_Model.models.prototype_classifier import prototype_scores_to_class_logits


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.hook_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def remove_hooks(self) -> None:
        """Remove registered forward hooks to prevent GPU memory leaks."""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
        self.activations = None

    def generate(
        self, input_tensor: torch.Tensor, target_class: str = "fake"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a normalized Grad-CAM heatmap in [0, 1] for `target_class`
        ('real' or 'fake'). Must NOT be called inside torch.inference_mode().
        """
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "GradCAM.generate() cannot run inside torch.inference_mode(). "
                "Call it outside inference_mode."
            )
        if self.hook_handle is None:
            raise RuntimeError("GradCAM hook has been removed. Re-instantiate GradCAM.")
        if target_class not in ("real", "fake"):
            raise ValueError("target_class must be 'real' or 'fake'.")

        was_training = self.model.training
        self.model.eval()
        self.activations = None

        try:
            with torch.enable_grad():
                scores = self.model(input_tensor)
                if self.activations is None:
                    raise RuntimeError(
                        "Target layer did not produce activations during forward pass."
                    )

                class_logits = prototype_scores_to_class_logits(scores)
                target_score = (
                    class_logits[:, 1] if target_class == "fake" else class_logits[:, 0]
                )

                gradients = torch.autograd.grad(
                    target_score.sum(),
                    self.activations,
                    retain_graph=False,
                    create_graph=False,
                )[0]

                weights = gradients.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu(
                    (weights * self.activations).sum(dim=1, keepdim=True)
                )

                cam = F.interpolate(
                    cam,
                    size=input_tensor.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )

                minimum = cam.amin(dim=(2, 3), keepdim=True)
                maximum = cam.amax(dim=(2, 3), keepdim=True)
                cam = (cam - minimum) / (maximum - minimum).clamp(min=1e-8)

                return cam.squeeze(1).detach(), scores.detach()
        finally:
            self.activations = None
            if was_training:
                self.model.train()