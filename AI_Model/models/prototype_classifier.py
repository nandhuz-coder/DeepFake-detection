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