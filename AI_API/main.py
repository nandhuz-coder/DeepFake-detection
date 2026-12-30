
from fastapi import FastAPI, UploadFile, File, HTTPException
import cv2
import numpy as np

from AI_Model.preprocessing.preprocess import preprocess_image_array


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


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):

    allowed_types = ["image/jpeg", "image/png"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are allowed."
        )

    contents = await file.read(10 * 1024 * 1024 + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    height, width = image.shape[:2]

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Preprocess the image
    try:
        processed_face = preprocess_image_array(image_rgb)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    return {
        "status": "success",
        "filename": file.filename,
        "original_width": width,
        "original_height": height,
        "processed_shape": list(processed_face.shape),
        "message": "Face detected and preprocessed successfully."
    }
