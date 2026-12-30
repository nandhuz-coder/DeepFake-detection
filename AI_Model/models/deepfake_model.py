import torch.nn as nn

from AI_Model.models.hybridnet import HybridNet
from AI_Model.models.prototype_classifier import PrototypeClassifier


class DeepfakeDetectionModel(nn.Module):
    def __init__(self, feature_dim=512, num_fake_prototypes=4):
        super(DeepfakeDetectionModel, self).__init__()

        self.feature_extractor = HybridNet(
            feature_dim=feature_dim
        )

        self.classifier = PrototypeClassifier(
            feature_dim=feature_dim,
            num_fake_prototypes=num_fake_prototypes
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        scores = self.classifier(features)

        return scores

    def predict_proba(self, x):
        features = self.feature_extractor(x)
        probabilities = self.classifier.predict_proba(features)

        return probabilities