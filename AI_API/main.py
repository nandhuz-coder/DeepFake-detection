from fastapi import FastAPI

app = FastAPI(
    title="Deepfake Detection API",
    description="AI-powered deepfake detection using HybridNet and Grad-CAM",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Deepfake Detection API is running",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }