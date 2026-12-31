import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

_FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_FACE_DETECTOR: cv2.CascadeClassifier | None = None


def _get_face_detector() -> cv2.CascadeClassifier:
    """
    Lazy per-process CascadeClassifier initializer.
    Safe with PyTorch DataLoader multiprocessing (fork/spawn) because each
    worker initializes and caches its own OpenCV detector instance.
    """
    global _FACE_DETECTOR
    if _FACE_DETECTOR is None:
        _FACE_DETECTOR = cv2.CascadeClassifier(_FACE_CASCADE_PATH)
    return _FACE_DETECTOR


def _crop_face_with_fallback(
    image_rgb: np.ndarray,
    margin: float = 0.25,
    fallback_to_full: bool = True,
) -> tuple[np.ndarray, bool]:
    """
    Detect the largest face and crop it with a percentage margin.
    Returns (cropped_or_full_image, face_found).
    Only catches OpenCV runtime errors; unexpected programming errors propagate.
    """
    detector = _get_face_detector()
    if detector.empty():
        if fallback_to_full:
            return image_rgb, False
        raise RuntimeError(f"Failed to load Haar cascade: {_FACE_CASCADE_PATH}")

    try:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
    except cv2.error:
        if fallback_to_full:
            return image_rgb, False
        raise

    if len(faces) == 0:
        if fallback_to_full:
            return image_rgb, False
        raise ValueError("No face detected in the image.")

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    img_h, img_w = image_rgb.shape[:2]

    pad_w = int(round(w * margin))
    pad_h = int(round(h * margin))

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)

    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        if fallback_to_full:
            return image_rgb, False
        raise ValueError("Face crop resulted in an empty image.")

    return crop, True


def default_video_id_from_path(image_path: Path) -> str:
    """
    Infer a stable video identifier from a frame path.
    Compatible with:
      - real/<video_id>/frame_00000.jpg          -> 'real/<video_id>'
      - fake/<video_id>/frame_00000.jpg          -> 'fake/<video_id>'
      - fake/<method>/<video_id>/frame_00000.jpg -> '<method>/<video_id>'
    """
    return f"{image_path.parent.parent.name}/{image_path.parent.name}"


class DeepfakeDataset(Dataset):
    """
    Consistent preprocessing dataset:
      1. Read BGR -> RGB uint8 (H, W, 3)
      2. Optional face crop with 25% margin + full-frame fallback (default: True)
      3. Resize to target_size (width, height) = (224, 224)
      4. Optional numpy_transform (e.g., apply_random_degradation on uint8 HWC)
      5. Convert to float32 tensor in [0.0, 1.0] with shape (3, H, W)
      6. Optional tensor_transform
    """

    def __init__(
        self,
        real_dir: str | Path,
        fake_dir: str | Path,
        numpy_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        tensor_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        use_face_crop: bool = True,
        face_margin: float = 0.25,
        fallback_to_full: bool = True,
        target_size: tuple[int, int] = (224, 224),
        validate_range: bool = True,
        return_meta: bool = False,
        video_id_fn: Callable[[Path], str] | None = None,
    ):
        if (
            isinstance(face_margin, bool)
            or not isinstance(face_margin, (int, float))
            or not math.isfinite(float(face_margin))
            or float(face_margin) < 0.0
        ):
            raise ValueError("face_margin must be a finite non-negative number.")

        if (
            not isinstance(target_size, (tuple, list))
            or len(target_size) != 2
            or not all(
                isinstance(d, int) and not isinstance(d, bool) and d > 0
                for d in target_size
            )
        ):
            raise ValueError(
                "target_size must be a (width, height) tuple of two positive integers."
            )

        self.real_dir = Path(real_dir)
        self.fake_dir = Path(fake_dir)
        self.numpy_transform = numpy_transform
        self.tensor_transform = tensor_transform
        self.use_face_crop = bool(use_face_crop)
        self.face_margin = float(face_margin)
        self.fallback_to_full = bool(fallback_to_full)
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.validate_range = bool(validate_range)
        self.return_meta = bool(return_meta)
        self.video_id_fn = video_id_fn or default_video_id_from_path

        self.samples: list[tuple[Path, int]] = []
        supported_extensions = {".jpg", ".jpeg", ".png"}

        for image_path in sorted(self.real_dir.rglob("*")):
            if image_path.suffix.lower() in supported_extensions:
                self.samples.append((image_path, 0))

        for image_path in sorted(self.fake_dir.rglob("*")):
            if image_path.suffix.lower() in supported_extensions:
                self.samples.append((image_path, 1))

        if not self.samples:
            raise ValueError("No images found in dataset folders.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]

        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image at {image_path}, got shape {image_bgr.shape}."
            )

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        if self.use_face_crop:
            image_rgb, _ = _crop_face_with_fallback(
                image_rgb,
                margin=self.face_margin,
                fallback_to_full=self.fallback_to_full,
            )

        image_rgb = cv2.resize(
            image_rgb, self.target_size, interpolation=cv2.INTER_AREA
        )

        if self.numpy_transform is not None:
            image_rgb = self.numpy_transform(image_rgb)
            if (
                not isinstance(image_rgb, np.ndarray)
                or image_rgb.ndim != 3
                or image_rgb.shape[2] != 3
                or image_rgb.dtype != np.uint8
            ):
                raise ValueError(
                    "numpy_transform must return a uint8 RGB array of shape (H, W, 3)."
                )

        image_tensor = (
            torch.from_numpy(np.ascontiguousarray(image_rgb))
            .permute(2, 0, 1)
            .float()
            .div(255.0)
        )

        if self.tensor_transform is not None:
            image_tensor = self.tensor_transform(image_tensor)
            if not isinstance(image_tensor, torch.Tensor):
                raise TypeError(
                    f"tensor_transform must return a torch.Tensor, got {type(image_tensor).__name__}."
                )

        if image_tensor.dtype != torch.float32:
            raise ValueError(
                f"Expected output tensor dtype torch.float32, got {image_tensor.dtype}."
            )

        expected_shape = (3, self.target_size[1], self.target_size[0])
        if image_tensor.shape != expected_shape:
            raise ValueError(
                f"Expected output tensor shape {expected_shape}, got {tuple(image_tensor.shape)}."
            )
        if not torch.isfinite(image_tensor).all():
            raise ValueError(f"Non-finite tensor values produced for image: {image_path}")
        if self.validate_range:
            if float(image_tensor.min().item()) < 0.0 or float(image_tensor.max().item()) > 1.0:
                raise ValueError(
                    f"Output tensor values must lie in [0.0, 1.0] for image: {image_path}"
                )

        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.return_meta:
            video_id = self.video_id_fn(image_path)
            if not isinstance(video_id, str) or not video_id.strip():
                raise ValueError(
                    f"video_id_fn must return a non-empty string for {image_path}, got {video_id!r}."
                )
            return image_tensor, label_tensor, video_id

        return image_tensor, label_tensor