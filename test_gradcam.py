import torch

from AI_Model.models.deepfake_model import DeepfakeDetectionModel
from AI_Model.explainability.gradcam import GradCAM


# Create the model
model = DeepfakeDetectionModel()

# Select the final feature extraction layer
target_layer = model.feature_extractor.se2

# Initialize Grad-CAM
gradcam = GradCAM(model, target_layer)

# Create a sample input image
input_tensor = torch.randn(1, 3, 224, 224)

# Generate heatmap
heatmap, scores = gradcam.generate(
    input_tensor,
    target_class="fake"
)

print("Heatmap shape:", heatmap.shape)
print("Scores shape:", scores.shape)
print("Heatmap finite:", torch.isfinite(heatmap).all().item())
print("Heatmap minimum:", heatmap.min().item())
print("Heatmap maximum:", heatmap.max().item())