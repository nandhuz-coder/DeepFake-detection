import math
import random
import cv2
import numpy as np


def _ensure_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """
    Validate an RGB HWC image and return a uint8 RGB array.
    - uint8 inputs: accepted in [0, 255].
    - floating-point inputs: must be finite and strictly within [0.0, 1.0].
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Input image must have shape (H, W, 3) for RGB, got {image.shape}."
        )

    if image.dtype == np.uint8:
        return image

    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError("Floating-point input image contains NaN or Inf values.")
        if float(image.min()) < 0.0 or float(image.max()) > 1.0:
            raise ValueError(
                "Floating-point input image must be in the explicit range [0.0, 1.0]."
            )
        return (image * 255.0).round().astype(np.uint8)

    raise ValueError(
        f"Unsupported image dtype {image.dtype}. Expected uint8 [0, 255] or float [0.0, 1.0]."
    )


def jpeg_compression(image: np.ndarray, quality: int = 50) -> np.ndarray:
    """Apply JPEG compression to an RGB HWC image and return RGB uint8."""
    if (
        isinstance(quality, bool)
        or not isinstance(quality, (int, np.integer))
        or not 1 <= int(quality) <= 100
    ):
        raise ValueError("JPEG quality must be an integer between 1 and 100.")
    image = _ensure_uint8_rgb(image)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(
        ".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    if not success:
        raise ValueError("JPEG compression failed.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("JPEG decoding failed.")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian blur to an RGB HWC image and return RGB uint8."""
    if (
        isinstance(kernel_size, bool)
        or not isinstance(kernel_size, (int, np.integer))
        or int(kernel_size) <= 0
        or int(kernel_size) % 2 == 0
    ):
        raise ValueError("Kernel size must be a positive odd integer.")
    image = _ensure_uint8_rgb(image)
    k = int(kernel_size)
    return cv2.GaussianBlur(image, (k, k), sigmaX=0)


def gaussian_noise(
    image: np.ndarray, mean: float = 0.0, std: float = 15.0
) -> np.ndarray:
    """Add Gaussian noise to an RGB HWC image and return RGB uint8."""
    if (
        isinstance(mean, bool)
        or not isinstance(mean, (int, float, np.number))
        or not math.isfinite(float(mean))
    ):
        raise ValueError("Noise mean must be a finite number.")
    if (
        isinstance(std, bool)
        or not isinstance(std, (int, float, np.number))
        or not math.isfinite(float(std))
        or float(std) < 0.0
    ):
        raise ValueError("Noise standard deviation must be a finite non-negative number.")

    image = _ensure_uint8_rgb(image)
    noise = np.random.normal(float(mean), float(std), image.shape)
    noisy_image = np.clip(image.astype(np.float32) + noise, 0.0, 255.0)
    return noisy_image.astype(np.uint8)


def apply_random_degradation(
    image: np.ndarray, probability: float = 0.5
) -> np.ndarray:
    """
    Randomly apply one degradation technique to an RGB HWC image.
    Always returns a new RGB uint8 NumPy (H, W, 3) array without mutating input.
    """
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float, np.number))
        or not math.isfinite(float(probability))
        or not 0.0 <= float(probability) <= 1.0
    ):
        raise ValueError("Probability must be a finite number between 0.0 and 1.0.")

    image = _ensure_uint8_rgb(image)
    if random.random() > float(probability):
        return image.copy()

    technique = random.choice(["jpeg", "blur", "noise"])
    if technique == "jpeg":
        return jpeg_compression(image, quality=random.randint(40, 80))
    if technique == "blur":
        return gaussian_blur(image, kernel_size=random.choice([3, 5]))
    return gaussian_noise(image, std=random.uniform(5.0, 20.0))