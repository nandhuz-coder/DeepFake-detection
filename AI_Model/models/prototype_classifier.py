import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeClassifier(nn.Module):
    def __init__(self, feature_dim=512, num_fake_prototypes=4):
        super(PrototypeClassifier, self).__init__()

        self.feature_dim = feature_dim
        self.num_fake_prototypes = num_fake_prototypes

        # One real prototype and multiple fake prototypes
        self.prototypes = nn.Parameter(
            torch.randn(num_fake_prototypes + 1, feature_dim)
        )

        # Learnable temperature for similarity scaling
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def forward(self, features):
        # Normalize features and prototypes
        features = F.normalize(features, p=2, dim=1)
        prototypes = F.normalize(self.prototypes, p=2, dim=1)

        # Calculate cosine similarity
        similarities = torch.matmul(features, prototypes.T)

        # Scale similarities
        temperature = torch.exp(self.log_temperature).clamp(min=0.01, max=100.0)
        scores = similarities / temperature

        return scores

    def predict_proba(self, features):
        scores = self.forward(features)

        prototype_probs = F.softmax(scores, dim=1)

        # Class 0 = Real
        # Classes 1–4 = Fake prototypes
        real_probability = prototype_probs[:, 0]

        fake_probability = prototype_probs[:, 1:].sum(dim=1)

        class_probabilities = torch.stack(
            [real_probability, fake_probability],
            dim=1
        )

        return class_probabilities

def prototype_classification_loss(scores, labels):
    """
    scores: [batch_size, 5]
    labels: [batch_size]
        0 = Real
        1 = Fake
    """

    real_scores = scores[:, 0]
    fake_scores = scores[:, 1:]

    # Real samples should match the real prototype
    real_loss = F.cross_entropy(
        scores,
        labels * 0
    )

    # Fake samples should match one of the fake prototypes
    fake_loss = F.cross_entropy(
        fake_scores,
        torch.zeros_like(labels)
    )

    # Apply the appropriate loss to each sample
    loss_mask = labels == 0

    if loss_mask.any() and (~loss_mask).any():
        loss = (
            real_loss * loss_mask.float().mean()
            + fake_loss * (~loss_mask).float().mean()
        )
    elif loss_mask.all():
        loss = real_loss
    else:
        loss = fake_loss

    return loss


def prototype_classification_loss(scores, labels):
    """
    scores: [batch_size, 5]
    labels: [batch_size]
        0 = Real
        1 = Fake
    """

    # Real prototype score
    real_scores = scores[:, 0]

    # Combine the scores of all fake prototypes
    fake_scores = torch.logsumexp(scores[:, 1:], dim=1)

    # Create two class scores: Real and Fake
    class_scores = torch.stack(
        [real_scores, fake_scores],
        dim=1
    )

    # Calculate classification loss
    loss = F.cross_entropy(class_scores, labels)

    return loss


