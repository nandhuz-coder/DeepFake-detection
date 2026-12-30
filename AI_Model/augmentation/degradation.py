import cv2
import numpy as np


def jpeg_compression(image, quality=50):
    """
    Apply JPEG compression to simulate image quality degradation.

    Args:
        image: RGB image as a NumPy array.
        quality: JPEG quality from 1 to 100.

    Returns:
        Compressed RGB image.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100.")

    if image.dtype != np.uint8:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    success, encoded = cv2.imencode(
        ".jpg",
        image_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:
        raise ValueError("JPEG compression failed.")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    compressed_image = cv2.cvtColor(
        decoded,
        cv2.COLOR_BGR2RGB
    )

    return compressed_image


def gaussian_blur(image, kernel_size=5):
    """
    Apply Gaussian blur to an image.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")

    if image.dtype != np.uint8:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    blurred_image = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=0
    )

    return blurred_image


def gaussian_noise(image, mean=0, std=15):
    """
    Add Gaussian noise to an image.

    Args:
        image: RGB image as a NumPy array.
        mean: Mean of the Gaussian noise.
        std: Standard deviation controlling noise strength.

    Returns:
        Noisy RGB image as uint8.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if std < 0:
        raise ValueError("Noise standard deviation cannot be negative.")

    if image.dtype != np.uint8:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    noise = np.random.normal(
        mean,
        std,
        image.shape
    )

    noisy_image = image.astype(np.float32) + noise

    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

    return noisy_image

def apply_random_degradation(image):
    """
    Randomly apply one degradation technique.
    """

    import random

    techniques = [
        jpeg_compression,
        gaussian_blur,
        gaussian_noise
    ]

    selected_technique = random.choice(techniques)

    if selected_technique == jpeg_compression:
        result = selected_technique(image, quality=50)

    elif selected_technique == gaussian_blur:
        result = selected_technique(image, kernel_size=5)

    else:
        result = selected_technique(image, std=15)

    # Convert output to normalized float32
    result = result.astype(np.float32) / 255.0

    return result


def apply_random_degradation(image, probability=0.5):
    """
    Randomly apply one degradation technique with a given probability.
    """

    import random

    if not 0.0 <= probability <= 1.0:
        raise ValueError("Probability must be between 0 and 1.")

    if random.random() > probability:
        return image.astype(np.float32)

    techniques = [
        lambda img: jpeg_compression(img, quality=50),
        lambda img: gaussian_blur(img, kernel_size=5),
        lambda img: gaussian_noise(img, std=15)
    ]

    result = random.choice(techniques)(image)

    return result.astype(np.float32) / 255.0


