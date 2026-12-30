import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None

        target_layer.register_forward_hook(
            self._save_activation
        )

    def _save_activation(self, module, inputs, output):
        self.activations = output


    def generate(self, input_tensor, target_class="fake"):

        self.model.eval()
        self.activations = None

        # Forward pass
        scores = self.model(input_tensor)

        # Select the target class score
        if target_class == "fake":
            target_score = torch.logsumexp(
                scores[:, 1:], dim=1
            )

        elif target_class == "real":
            target_score = scores[:, 0]

        else:
            raise ValueError(
                "target_class must be 'real' or 'fake'"
            )

        # Calculate gradients
        gradients = torch.autograd.grad(
            target_score.sum(),
            self.activations
        )[0]

        # Calculate channel weights
        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Generate Grad-CAM heatmap
        cam = torch.relu(
            (weights * self.activations).sum(dim=1, keepdim=True)
        )

        # Resize heatmap to input image dimensions
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        # Normalize heatmap
        minimum = cam.amin(dim=(2, 3), keepdim=True)
        maximum = cam.amax(dim=(2, 3), keepdim=True)

        cam = (cam - minimum) / (
            maximum - minimum
        ).clamp(min=1e-8)

        return cam.squeeze(1), scores

    