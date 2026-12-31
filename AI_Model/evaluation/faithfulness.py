import torch
import torch.nn as nn


def _validate_faithfulness_inputs(
    image: torch.Tensor, heatmap: torch.Tensor, steps: int
) -> None:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(
            f"image must be a 4D tensor [B, C, H, W], got shape {getattr(image, 'shape', None)}."
        )
    if not image.is_floating_point():
        raise ValueError(f"image must be a floating-point tensor, got dtype {image.dtype}.")
    if not torch.isfinite(image).all():
        raise ValueError("image tensor contains NaN or Inf values.")

    if not isinstance(heatmap, torch.Tensor) or heatmap.ndim != 3:
        raise ValueError(
            f"heatmap must be a 3D tensor [B, H, W], got shape {getattr(heatmap, 'shape', None)}."
        )
    if not torch.isfinite(heatmap).all():
        raise ValueError("heatmap tensor contains NaN or Inf values.")
    if heatmap.device != image.device:
        raise ValueError(
            f"image ({image.device}) and heatmap ({heatmap.device}) must be on the same device."
        )
    if (
        heatmap.shape[0] != image.shape[0]
        or heatmap.shape[1] != image.shape[2]
        or heatmap.shape[2] != image.shape[3]
    ):
        raise ValueError(
            f"heatmap shape {tuple(heatmap.shape)} does not match image [B, _, H, W] "
            f"{(image.shape[0], image.shape[2], image.shape[3])}."
        )
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer.")


def _validate_proba_output(probs: torch.Tensor, expected_batch_size: int) -> torch.Tensor:
    if not isinstance(probs, torch.Tensor) or probs.ndim != 2 or probs.shape != (expected_batch_size, 2):
        raise ValueError(
            f"model.predict_proba() must return shape ({expected_batch_size}, 2), "
            f"got {getattr(probs, 'shape', None)}."
        )
    if not torch.isfinite(probs).all():
        raise ValueError("model.predict_proba() returned NaN or Inf probabilities.")
    if float(probs.min().item()) < 0.0 or float(probs.max().item()) > 1.0:
        raise ValueError("model.predict_proba() returned probabilities outside [0.0, 1.0].")
    return probs


def deletion_test(
    model: nn.Module,
    image: torch.Tensor,
    heatmap: torch.Tensor,
    steps: int = 10,
) -> torch.Tensor:
    """
    Measure how the predicted fake probability changes as the most important
    heatmap pixels are progressively masked to 0.0.

    Returns:
        Tensor of shape [batch_size, steps + 1] with fake probabilities in [0, 1].
    """
    _validate_faithfulness_inputs(image, heatmap, steps)

    was_training = model.training
    model.eval()

    batch_size, channels, height, width = image.shape
    total_pixels = height * width

    flat_heatmap = heatmap.reshape(batch_size, total_pixels)
    sorted_indices = torch.argsort(flat_heatmap, dim=1, descending=True)
    flat_image = image.reshape(batch_size, channels, total_pixels)

    deletion_scores: list[torch.Tensor] = []

    try:
        with torch.inference_mode():
            for step in range(steps + 1):
                modified_image = flat_image.clone()
                num_pixels = int(round(step * total_pixels / steps))

                if num_pixels > 0:
                    indices = sorted_indices[:, :num_pixels]
                    modified_image.scatter_(
                        2,
                        indices.unsqueeze(1).expand(-1, channels, -1),
                        0.0,
                    )

                probs = _validate_proba_output(
                    model.predict_proba(modified_image.reshape_as(image)),
                    batch_size,
                )
                deletion_scores.append(probs[:, 1])

        return torch.stack(deletion_scores, dim=1)
    finally:
        if was_training:
            model.train()


def insertion_test(
    model: nn.Module,
    image: torch.Tensor,
    heatmap: torch.Tensor,
    steps: int = 10,
) -> torch.Tensor:
    """
    Measure how the predicted fake probability changes as the most important
    heatmap pixels are progressively revealed from a zero baseline.

    Returns:
        Tensor of shape [batch_size, steps + 1] with fake probabilities in [0, 1].
    """
    _validate_faithfulness_inputs(image, heatmap, steps)

    was_training = model.training
    model.eval()

    batch_size, channels, height, width = image.shape
    total_pixels = height * width

    flat_heatmap = heatmap.reshape(batch_size, total_pixels)
    sorted_indices = torch.argsort(flat_heatmap, dim=1, descending=True)
    flat_image = image.reshape(batch_size, channels, total_pixels)

    modified_image = torch.zeros_like(flat_image)
    insertion_scores: list[torch.Tensor] = []

    try:
        with torch.inference_mode():
            for step in range(steps + 1):
                num_pixels = int(round(step * total_pixels / steps))

                if num_pixels > 0:
                    indices = sorted_indices[:, :num_pixels]
                    expanded_indices = indices.unsqueeze(1).expand(-1, channels, -1)
                    modified_image.scatter_(
                        2,
                        expanded_indices,
                        flat_image.gather(2, expanded_indices),
                    )

                probs = _validate_proba_output(
                    model.predict_proba(modified_image.reshape_as(image)),
                    batch_size,
                )
                insertion_scores.append(probs[:, 1])

        return torch.stack(insertion_scores, dim=1)
    finally:
        if was_training:
            model.train()


def calculate_auc(scores: torch.Tensor) -> torch.Tensor:
    """
    Calculate normalized Area Under the Curve in [0, 1] for probability curves
    of shape [batch_size, steps + 1].
    """
    if not isinstance(scores, torch.Tensor) or scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError(
            "scores must be a 2D tensor [batch_size, num_points] with num_points >= 2."
        )
    if not scores.is_floating_point():
        raise ValueError(f"scores must be a floating-point tensor, got dtype {scores.dtype}.")
    if not torch.isfinite(scores).all():
        raise ValueError("scores tensor contains NaN or Inf values.")
    if float(scores.min().item()) < 0.0 or float(scores.max().item()) > 1.0:
        raise ValueError("scores must lie within [0.0, 1.0] for normalized AUC.")

    x = torch.linspace(
        0.0, 1.0, scores.shape[1], device=scores.device, dtype=scores.dtype
    )
    return torch.trapezoid(scores, x=x, dim=1)