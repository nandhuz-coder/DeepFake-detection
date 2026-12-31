import math
from pathlib import Path
import threading

import cv2
import numpy as np

_FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_THREAD_LOCAL = threading.local()


def _get_face_detector() -> cv2.CascadeClassifier:
    """
    Lazy per-thread (and per-process) Haar cascade initializer.
    Each thread gets its own CascadeClassifier instance, avoiding both
    initialization races and OpenCV multi-thread sharing issues.
    """
    detector = getattr(_THREAD_LOCAL, "face_detector", None)
    if detector is None:
        detector = cv2.CascadeClassifier(_FACE_CASCADE_PATH)
        _THREAD_LOCAL.face_detector = detector
    return detector


def _validate_rgb_image(image: np.ndarray, require_uint8: bool = False) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image.shape}.")
    if require_uint8 and image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image, got dtype {image.dtype}.")


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk and convert it from BGR to RGB uint8."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel BGR image at {image_path}, got shape {image.shape}."
        )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def detect_and_crop_face(
    image: np.ndarray,
    margin: float = 0.25,
    fallback_to_full: bool = True,
) -> np.ndarray:
    """
    Detect the largest face in a uint8 RGB image and crop it with a percentage margin.

    Args:
        image: RGB uint8 image of shape (H, W, 3).
        margin: Fractional padding added around the bounding box (default: 0.25).
        fallback_to_full: If True (default, matching DeepfakeDataset), return a copy
            of the full frame when no face is detected or OpenCV detection fails.
            If False, raise ValueError/RuntimeError.
    """
    _validate_rgb_image(image, require_uint8=True)

    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(float(margin))
        or float(margin) < 0.0
    ):
        raise ValueError("margin must be a finite non-negative number.")

    detector = _get_face_detector()
    if detector.empty():
        if fallback_to_full:
            return image.copy()
        raise RuntimeError(f"Failed to load Haar cascade: {_FACE_CASCADE_PATH}")

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
    except cv2.error:
        if fallback_to_full:
            return image.copy()
        raise

    if len(faces) == 0:
        if fallback_to_full:
            return image.copy()
        raise ValueError("No face detected in the image.")

    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    img_h, img_w = image.shape[:2]

    pad_w = int(round(w * float(margin)))
    pad_h = int(round(h * float(margin)))

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)

    cropped_face = image[y1:y2, x1:x2]
    if cropped_face.size == 0:
        if fallback_to_full:
            return image.copy()
        raise ValueError("Face crop resulted in an empty image.")

    return cropped_face.copy()


def resize_face(
    face_image: np.ndarray, size: tuple[int, int] = (224, 224)
) -> np.ndarray:
    """Resize an RGB image to the required model input size (width, height)."""
    _validate_rgb_image(face_image, require_uint8=False)
    if (
        not isinstance(size, (tuple, list))
        or len(size) != 2
        or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in size)
    ):
        raise ValueError(
            "size must be a (width, height) tuple of two positive integers."
        )
    return cv2.resize(face_image, (int(size[0]), int(size[1])), interpolation=cv2.INTER_AREA)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize an HWC 3-channel RGB image to float32 in [0.0, 1.0].
    Prevents double normalization if a float image in [0.0, 1.0] is passed.
    """
    _validate_rgb_image(image, require_uint8=False)

    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0

    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError("Floating-point image contains NaN or Inf values.")
        if float(image.min()) < 0.0 or float(image.max()) > 1.0:
            raise ValueError(
                "Floating-point image must already be normalized in [0.0, 1.0]."
            )
        return image.astype(np.float32, copy=True)

    raise ValueError(
        f"Unsupported image dtype {image.dtype}. Expected uint8 or float in [0.0, 1.0]."
    )


def preprocess_image_array(
    image: np.ndarray,
    margin: float = 0.25,
    fallback_to_full: bool = True,
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Preprocess an RGB uint8 image array:
      1. Detect and crop the largest face (with margin + fallback)
      2. Resize to (224, 224)
      3. Normalize pixel values to float32 in [0.0, 1.0]
    """
    _validate_rgb_image(image, require_uint8=True)
    face = detect_and_crop_face(
        image, margin=margin, fallback_to_full=fallback_to_full
    )
    resized_face = resize_face(face, size=size)
    return normalize_image(resized_face)


def preprocess_image(
    image_path: str | Path,
    margin: float = 0.25,
    fallback_to_full: bool = True,
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Load an image from disk and run the full face preprocessing pipeline."""
    image = load_image(image_path)
    return preprocess_image_array(
        image, margin=margin, fallback_to_full=fallback_to_full, size=size
    )


def save_processed_face(image: np.ndarray, output_path: str | Path) -> str | Path:
    """
    Save a validated RGB image (uint8 [0, 255] or finite float [0.0, 1.0]) to disk.
    """
    _validate_rgb_image(image, require_uint8=False)

    if image.dtype == np.uint8:
        image_uint8 = image
    elif np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError("Cannot save image containing NaN or Inf values.")
        if float(image.min()) < 0.0 or float(image.max()) > 1.0:
            raise ValueError(
                "Floating-point image must be in [0.0, 1.0] before saving."
            )
        image_uint8 = (image * 255.0).round().astype(np.uint8)
    else:
        raise ValueError(
            f"Unsupported image dtype {image.dtype}. Expected uint8 or float in [0.0, 1.0]."
        )

    image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
    success = cv2.imwrite(str(output_path), image_bgr)
    if not success:
        raise IOError(f"Could not save image: {output_path}")

    return output_path