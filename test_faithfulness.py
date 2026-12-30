import torch

from AI_Model.models.deepfake_model import DeepfakeDetectionModel
from AI_Model.explainability.gradcam import GradCAM
from AI_Model.evaluation.faithfulness import deletion_test
from AI_Model.evaluation.faithfulness import insertion_test

# Initialize model
model = DeepfakeDetectionModel()
model.eval()

# Sample image
image = torch.randn(1, 3, 224, 224)

# Generate Grad-CAM heatmap
gradcam = GradCAM(
    model,
    model.feature_extractor.se2
)

heatmap, scores = gradcam.generate(
    image,
    target_class="fake"
)

# Run deletion test
deletion_scores = deletion_test(
    model,
    image,
    heatmap,
    steps=10
)

# Run insertion test
insertion_scores = insertion_test(
    model,
    image,
    heatmap,
    steps=10
)

print("\nInsertion scores shape:", insertion_scores.shape)
print(
    "Insertion scores finite:",
    torch.isfinite(insertion_scores).all().item()
)
print(
    "Initial fake score:",
    insertion_scores[0, 0].item()
)
print(
    "Final fake score:",
    insertion_scores[0, -1].item()
)


print("Heatmap shape:", heatmap.shape)
print("Deletion scores shape:", deletion_scores.shape)
print("Scores finite:", torch.isfinite(deletion_scores).all().item())
print("Original fake score:", deletion_scores[0, 0].item())
print("Final fake score:", deletion_scores[0, -1].item())