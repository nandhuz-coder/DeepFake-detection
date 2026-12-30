# DeepFake Detection

This repository contains the project structure for a deepfake detection application, with areas for AI model development, APIs, a backend, and a frontend.

## Project structure

- `AI_Model/` — model-related work, organized into augmentation, preprocessing, training, evaluation, explainability, and model directories. Generated checkpoints belong in `AI_Model/checkpoints/`.
- `AI_API/` — API-related project files.
- `backend/` — backend controllers, middleware, models, and routes.
- `frontend/` — frontend application files.
- `documentation/` — project documentation.

## Getting started

Use Python 3 and create a virtual environment for Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

There is not yet a Python dependency manifest or documented application entry point in this repository. Add the project's dependencies (for example, in `requirements.txt`) and update this section with the install and run commands when those are established.

## Generated files

The root `.gitignore` excludes Python caches, virtual environments, local environment files, and generated model weights/checkpoints. Keep secrets and local-only configuration out of version control.
