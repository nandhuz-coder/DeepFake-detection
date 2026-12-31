import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def prototype_scores_to_class_logits(scores: torch.Tensor) -> torch.Tensor:
    """
    Convert prototype scores [batch_size, 1 + num_fake_prototypes] into
    binary class logits [batch_size, 2] (0 = Real, 1 = Fake).

    Uses log-mean-exp on fake prototypes so equal similarity across all
    prototypes yields a neutral 50/50 prior.
    """
    if not isinstance(scores, torch.Tensor):
        raise TypeError("scores must be a torch.Tensor.")
    if scores.ndim != 2:
        raise ValueError(
            f"scores must be a 2D tensor [batch_size, num_prototypes], got shape {tuple(scores.shape)}."
        )
    if scores.shape[1] < 2:
        raise ValueError(
            f"scores must have at least 2 columns (1 real + >=1 fake prototype), got {scores.shape[1]}."
        )
    if not torch.isfinite(scores).all():
        raise ValueError("scores tensor contains NaN or Inf values.")

    num_fake_prototypes = scores.shape[1] - 1
    real_scores = scores[:, 0]
    fake_scores = torch.logsumexp(scores[:, 1:], dim=1) - math.log(num_fake_prototypes)
    return torch.stack([real_scores, fake_scores], dim=1)


def prototype_scores_to_proba(scores: torch.Tensor) -> torch.Tensor:
    """Convert raw prototype scores to binary probabilities [batch_size, 2]."""
    class_logits = prototype_scores_to_class_logits(scores)
    return F.softmax(class_logits, dim=1)


class PrototypeClassifier(nn.Module):
    def __init__(self, feature_dim=512, num_fake_prototypes=4, init_temperature=0.1):
        super(PrototypeClassifier, self).__init__()
        if not isinstance(feature_dim, int) or isinstance(feature_dim, bool) or feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer.")
        if (
            not isinstance(num_fake_prototypes, int)
            or isinstance(num_fake_prototypes, bool)
            or num_fake_prototypes < 1
        ):
            raise ValueError("num_fake_prototypes must be a positive integer.")
        if not isinstance(init_temperature, (int, float)) or isinstance(init_temperature, bool):
            raise ValueError("init_temperature must be a positive finite number.")
        if not math.isfinite(float(init_temperature)) or float(init_temperature) <= 0.0:
            raise ValueError("init_temperature must be a positive finite number.")

        self.feature_dim = feature_dim
        self.num_fake_prototypes = num_fake_prototypes

        # 1 real prototype + num_fake_prototypes fake prototypes
        self.prototypes = nn.Parameter(
            torch.randn(num_fake_prototypes + 1, feature_dim)
        )

        # Learnable log-temperature (init_temperature=0.1 -> log_temp ≈ -2.3026)
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(float(init_temperature)), dtype=torch.float32)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a torch.Tensor.")
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected features of shape [batch_size, {self.feature_dim}], "
                f"got {tuple(features.shape)}."
            )
        if not torch.isfinite(features).all():
            raise ValueError("Input features contain NaN or Inf values.")

        features = F.normalize(features, p=2, dim=1)
        prototypes = F.normalize(self.prototypes, p=2, dim=1)
        similarities = torch.matmul(features, prototypes.T)

        temperature = torch.exp(self.log_temperature).clamp(min=0.01, max=100.0)
        if not torch.isfinite(temperature).all() or float(temperature.item()) <= 0.0:
            raise RuntimeError(f"Invalid non-positive or non-finite temperature: {temperature}")

        return similarities / temperature

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        scores = self.forward(features)
        return prototype_scores_to_proba(scores)


def prototype_classification_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    scores: [batch_size, 1 + num_fake_prototypes]
    labels: 1D integer tensor [batch_size] with values in {0, 1}
    class_weights: optional 1D tensor of length 2
    """
    class_logits = prototype_scores_to_class_logits(scores)

    if not isinstance(labels, torch.Tensor):
        raise TypeError("labels must be a torch.Tensor.")
    if labels.ndim != 1:
        raise ValueError(
            f"labels must be a 1D tensor [batch_size], got shape {tuple(labels.shape)}."
        )
    if labels.shape[0] != scores.shape[0]:
        raise ValueError(
            f"Batch size mismatch: scores has {scores.shape[0]}, labels has {labels.shape[0]}."
        )
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise ValueError(f"labels must be an integer tensor, got dtype {labels.dtype}.")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must contain only binary values 0 (Real) and 1 (Fake).")

    labels = labels.to(device=scores.device, dtype=torch.long)

    if class_weights is not None:
        if not isinstance(class_weights, torch.Tensor):
            class_weights = torch.as_tensor(
                class_weights, dtype=scores.dtype, device=scores.device
            )
        if class_weights.ndim != 1 or class_weights.numel() != 2:
            raise ValueError(
                f"class_weights must be a 1D tensor with exactly 2 elements, "
                f"got shape {tuple(class_weights.shape)}."
            )
        if not torch.isfinite(class_weights).all() or torch.any(class_weights <= 0):
            raise ValueError("class_weights must contain finite positive values.")
        class_weights = class_weights.to(device=scores.device, dtype=scores.dtype)

    return F.cross_entropy(class_logits, labels, weight=class_weights)