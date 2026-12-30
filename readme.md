# DeepFake Detection

A Python-based deepfake detection project for image and video preprocessing, prototype-based classification, explainability, and API deployment.

> Current API status: the `/upload-image` endpoint detects and preprocesses faces. Full model inference is not yet connected to the API.

## Overview

The repository combines:

- **HybridNet**, a PyTorch feature extractor with residual, depthwise-separable, and squeeze-and-excitation blocks.
- **PrototypeClassifier**, which compares image features against one real and four fake prototypes.
- **Face preprocessing** for loading, face detection, cropping, resizing, and normalization.
- **Video preprocessing** for frame extraction and face processing.
- **Grad-CAM** for visualizing regions that influence fake or real predictions.
- **Faithfulness evaluation** for deletion and insertion tests.
- **FastAPI**, providing image upload and health-check endpoints.

## Repository structure

```text
AI_Model/
  augmentation/       Data degradation utilities
  evaluation/         Cross-dataset and faithfulness evaluation
  explainability/     Grad-CAM implementation
  models/             HybridNet and prototype classifier
  preprocessing/      Image and video preprocessing
  training/           Dataset and training utilities
AI_API/
  main.py             FastAPI application
backend/
  controllers/
  middleware/
  models/
  routes/
frontend/
  public/
    css/
    images/
    js/
  views/
documentation/
test_gradcam.py       Grad-CAM smoke test
test_faithfulness.py  Faithfulness evaluation smoke test
```

## Requirements

- Python 3.10 or later
- PyTorch
- OpenCV
- NumPy
- FastAPI
- Uvicorn

The repository includes `requirements.txt` for the Python environment. Review pinned package versions if you use a different Python version or platform.

## Installation

From the repository root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch opencv-python numpy fastapi uvicorn
python -m pip install -r requirements.txt
```

You can omit the individual `pip install` commands if `requirements.txt` already contains every package needed by your environment.

## Run the API

Start the FastAPI application with:

```powershell
uvicorn AI_API.main:app --reload
```

Open:

- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### Upload an image

Send a JPG or PNG image to the upload endpoint:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/upload-image" -F "file=@C:\path\to\image.jpg"
```

The endpoint accepts files up to 10 MB and requires a detectable frontal face.

## Train the model

Prepare two directories containing real and fake training images:

```text
dataset/
  real/
  fake/
```

Then train the model from Python:

```powershell
python -c "from AI_Model.training.train import train_model; train_model('dataset/real', 'dataset/fake', epochs=10, batch_size=16)"
```

Supported image formats are JPG, JPEG, and PNG. Training uses an 80/20 random train-validation split.

## Explainability tests

Run the Grad-CAM smoke test:

```powershell
python test_gradcam.py
```

Run the deletion and insertion faithfulness checks:

```powershell
python test_faithfulness.py
```

Both tests use synthetic random input tensors and verify the generated tensor shapes and finite values.

## Model API

`DeepfakeDetectionModel` produces prototype similarity scores. Real and fake probabilities are available through `predict_proba()`:

```python
from AI_Model.models.deepfake_model import DeepfakeDetectionModel

model = DeepfakeDetectionModel()
probabilities = model.predict_proba(input_tensor)
```

`input_tensor` must be a PyTorch tensor shaped as `[batch_size, 3, 224, 224]`.

## Generated files and secrets

The `.gitignore` excludes Python caches, virtual environments, environment files, datasets, generated media, and model weights or checkpoints. Keep API keys and local credentials outside version control.
