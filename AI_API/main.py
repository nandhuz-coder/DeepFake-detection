import base64
from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
import tempfile
import threading
import warnings

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from AI_Model.explainability.gradcam import GradCAM
from AI_Model.models.deepfake_model import DeepfakeDetectionModel
from AI_Model.models.prototype_classifier import prototype_scores_to_proba
from AI_Model.preprocessing.preprocess import preprocess_image_array
from AI_Model.preprocessing.video_preprocess import (
    get_video_info,
    open_video,
    preprocess_video,
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 8192
MAX_IMAGE_PIXELS = 25_000_000  # 25 MP

MAX_VIDEO_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_VIDEO_DURATION_SECONDS = 120.0  # 2 minutes
MAX_VIDEO_SOURCE_FRAMES = 3600

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

_INFERENCE_LOCK = threading.Lock()
_STATE: dict = {
    "model": None,
    "gradcam": None,
    "device": None,
    "checkpoint_loaded": False,
}


def _load_model_and_gradcam() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepfakeDetectionModel().to(device)
    checkpoint_loaded = False

    checkpoint_path = os.getenv("MODEL_CHECKPOINT_PATH", "").strip()
    if checkpoint_path:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"MODEL_CHECKPOINT_PATH not found: {ckpt_file}")

        # Safe deserialization: compatible with train.py checkpoints (tensors + primitives).
        checkpoint = torch.load(ckpt_file, map_location=device, weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError(
                f"Expected checkpoint to be a dict, got {type(checkpoint).__name__}."
            )

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            if not isinstance(state_dict, dict):
                raise ValueError("Checkpoint 'model_state_dict' must be a dict.")
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=True)
        checkpoint_loaded = True
    else:
        warnings.warn(
            "MODEL_CHECKPOINT_PATH is not set. Running API without a loaded checkpoint; "
            "predictions and Grad-CAM heatmaps are for integration testing only.",
            UserWarning,
            stacklevel=2,
        )

    model.eval()
    gradcam = GradCAM(model, model.feature_extractor.se2)

    _STATE["model"] = model
    _STATE["gradcam"] = gradcam
    _STATE["device"] = device
    _STATE["checkpoint_loaded"] = checkpoint_loaded


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model_and_gradcam()
    try:
        yield
    finally:
        with _INFERENCE_LOCK:
            if _STATE["gradcam"] is not None:
                _STATE["gradcam"].remove_hooks()
            _STATE["model"] = None
            _STATE["gradcam"] = None
            _STATE["device"] = None
            _STATE["checkpoint_loaded"] = False


app = FastAPI(
    title="Deepfake Detection API",
    description="AI-powered deepfake detection using HybridNet and Grad-CAM",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _face_array_to_tensor(face_rgb_float: np.ndarray, device: torch.device) -> torch.Tensor:
    return (
        torch.from_numpy(np.ascontiguousarray(face_rgb_float))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )


def _encode_gradcam_overlay_base64(
    face_rgb_float: np.ndarray, heatmap_2d: np.ndarray, alpha: float = 0.45
) -> str:
    face_uint8 = (np.clip(face_rgb_float, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    face_bgr = cv2.cvtColor(face_uint8, cv2.COLOR_RGB2BGR)

    heatmap_uint8 = (np.clip(heatmap_2d, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay_bgr = cv2.addWeighted(face_bgr, 1.0 - alpha, heatmap_color, alpha, 0.0)
    success, encoded = cv2.imencode(".png", overlay_bgr)
    if not success:
        raise RuntimeError("Failed to encode Grad-CAM overlay as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _validate_image_header(contents: bytes) -> tuple[int, int]:
    """
    Parse image dimensions from the encoded header before full pixel decompression
    to protect against decompression bombs and excessive memory allocation.
    """
    try:
        with Image.open(BytesIO(contents)) as img:
            width, height = img.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid or corrupted image: {exc}")

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}.")
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValueError(
            f"Image dimensions {width}x{height} exceed maximum allowed {MAX_IMAGE_DIMENSION}px."
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image pixel count ({width * height}) exceeds maximum allowed ({MAX_IMAGE_PIXELS})."
        )
    return width, height


def _decode_image_bytes(contents: bytes) -> tuple[np.ndarray, int, int]:
    _validate_image_header(contents)

    image_array = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Invalid or corrupted image.")

    height, width = image_bgr.shape[:2]
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValueError(
            f"Image dimensions {width}x{height} exceed maximum allowed {MAX_IMAGE_DIMENSION}px."
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image pixel count ({width * height}) exceeds maximum allowed ({MAX_IMAGE_PIXELS})."
        )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb, width, height


async def _read_and_decode_image(file: UploadFile) -> tuple[np.ndarray, int, int]:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are allowed.",
        )

    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413, detail="Image size must not exceed 10 MB."
        )

    try:
        return await run_in_threadpool(_decode_image_bytes, contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _run_image_inference(image_rgb: np.ndarray) -> dict:
    processed_face = preprocess_image_array(image_rgb)
    input_tensor = _face_array_to_tensor(processed_face, _STATE["device"])

    # Protect shared model and GradCAM activation hook against concurrent requests.
    with _INFERENCE_LOCK:
        cam, scores = _STATE["gradcam"].generate(input_tensor, target_class="fake")

    probs = prototype_scores_to_proba(scores)[0]
    real_prob = float(probs[0].item())
    fake_prob = float(probs[1].item())
    prediction = "Fake" if fake_prob >= 0.5 else "Real"
    confidence = fake_prob if prediction == "Fake" else real_prob

    gradcam_b64 = _encode_gradcam_overlay_base64(processed_face, cam[0].cpu().numpy())
    return {
        "prediction": prediction,
        "confidence": round(confidence, 6),
        "real_probability": round(real_prob, 6),
        "fake_probability": round(fake_prob, 6),
        "gradcam_overlay_base64": gradcam_b64,
    }


def _run_video_inference(tmp_path: str) -> dict:
    cap = open_video(tmp_path)
    try:
        info = get_video_info(cap)
    finally:
        cap.release()

    if info["duration"] > MAX_VIDEO_DURATION_SECONDS:
        raise ValueError(
            f"Video duration ({info['duration']:.1f}s) exceeds maximum "
            f"allowed ({MAX_VIDEO_DURATION_SECONDS:.0f}s)."
        )
    if info["total_frames"] > MAX_VIDEO_SOURCE_FRAMES:
        raise ValueError(
            f"Video frame count ({info['total_frames']}) exceeds maximum "
            f"allowed ({MAX_VIDEO_SOURCE_FRAMES})."
        )

    processed_faces, skipped_frames = preprocess_video(
        tmp_path, frame_interval=30, max_frames=20
    )

    batch_tensor = torch.stack(
        [
            torch.from_numpy(np.ascontiguousarray(face)).permute(2, 0, 1).float()
            for face in processed_faces
        ],
        dim=0,
    ).to(_STATE["device"])

    with _INFERENCE_LOCK:
        with torch.inference_mode():
            frame_probs = (
                _STATE["model"].predict_proba(batch_tensor)[:, 1].cpu().tolist()
            )

        most_suspicious_idx = int(np.argmax(frame_probs))
        suspicious_face = processed_faces[most_suspicious_idx]
        suspicious_tensor = _face_array_to_tensor(suspicious_face, _STATE["device"])
        cam, _ = _STATE["gradcam"].generate(suspicious_tensor, target_class="fake")

    mean_fake_prob = float(np.mean(frame_probs))
    mean_real_prob = 1.0 - mean_fake_prob
    prediction = "Fake" if mean_fake_prob >= 0.5 else "Real"
    confidence = mean_fake_prob if prediction == "Fake" else mean_real_prob

    gradcam_b64 = _encode_gradcam_overlay_base64(
        suspicious_face, cam[0].cpu().numpy()
    )

    return {
        "prediction": prediction,
        "confidence": round(confidence, 6),
        "real_probability": round(mean_real_prob, 6),
        "fake_probability": round(mean_fake_prob, 6),
        "frames_analyzed": len(processed_faces),
        "skipped_frames": skipped_frames,
        "most_suspicious_frame_index": most_suspicious_idx,
        "frame_fake_probabilities": [round(p, 6) for p in frame_probs],
        "gradcam_overlay_base64": gradcam_b64,
    }


@app.get("/")
def home():
    return {
        "message": "Deepfake Detection API is running",
        "status": "success",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": _STATE["model"] is not None,
        "checkpoint_loaded": _STATE["checkpoint_loaded"],
        "model_trained": _STATE["checkpoint_loaded"],
        "device": str(_STATE["device"]) if _STATE["device"] is not None else None,
    }


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    image_rgb, width, height = await _read_and_decode_image(file)

    try:
        processed_face = await run_in_threadpool(preprocess_image_array, image_rgb)
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "status": "success",
        "filename": file.filename,
        "original_width": width,
        "original_height": height,
        "processed_shape": list(processed_face.shape),
        "message": "Face detected and preprocessed successfully.",
    }


@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    if _STATE["model"] is None or _STATE["gradcam"] is None:
        raise HTTPException(status_code=503, detail="Model is not initialized.")

    image_rgb, _, _ = await _read_and_decode_image(file)

    try:
        result = await run_in_threadpool(_run_image_inference, image_rgb)
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "status": "success",
        "filename": file.filename,
        "checkpoint_loaded": _STATE["checkpoint_loaded"],
        "model_trained": _STATE["checkpoint_loaded"],
        **result,
    }


@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    if _STATE["model"] is None or _STATE["gradcam"] is None:
        raise HTTPException(status_code=503, detail="Model is not initialized.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}.",
        )

    contents = await file.read(MAX_VIDEO_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(contents) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=413, detail="Video size must not exceed 50 MB."
        )

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(contents)
            tmp_path = tmp_file.name

        try:
            result = await run_in_threadpool(_run_video_inference, tmp_path)
        except (ValueError, cv2.error) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        return {
            "status": "success",
            "filename": file.filename,
            "checkpoint_loaded": _STATE["checkpoint_loaded"],
            "model_trained": _STATE["checkpoint_loaded"],
            **result,
        }
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.remove(tmp_path)