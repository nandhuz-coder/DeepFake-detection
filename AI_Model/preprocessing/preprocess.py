import cv2
from pathlib import Path


def load_image(image_path: str):
    """
    Load an image and convert it from BGR to RGB.

    Args:
        image_path: Path to the input image.

    Returns:
        RGB image as a NumPy array.

    Raises:
        FileNotFoundError: If the image does not exist.
        ValueError: If OpenCV cannot read the image.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


def detect_and_crop_face(image):
    """
    Detect the largest face and crop it from an RGB image.

    Args:
        image: RGB image as a NumPy array.

    Returns:
        Cropped face image.

    Raises:
        ValueError: If no face is detected.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        raise ValueError("No face detected in the image.")

    # Select the largest detected face
    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])

    cropped_face = image[y:y + h, x:x + w]

    return cropped_face

def resize_face(face_image, size=(224, 224)):
    """
    Resize a cropped face to the required model input size.
    """

    if face_image is None or face_image.size == 0:
        raise ValueError("Invalid face image.")

    resized_face = cv2.resize(
        face_image,
        size,
        interpolation=cv2.INTER_AREA
    )

    return resized_face


import numpy as np


def normalize_image(image):
    """
    Normalize image pixel values from 0-255 to 0-1.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid image.")

    normalized_image = image.astype(np.float32) / 255.0

    return normalized_image

def preprocess_image(image_path):
    """
    Complete image preprocessing pipeline:
    1. Load image
    2. Detect and crop face
    3. Resize face to 224x224
    4. Normalize pixel values
    """

    image = load_image(image_path)

    face = detect_and_crop_face(image)

    resized_face = resize_face(face)

    normalized_face = normalize_image(resized_face)

    return normalized_face

def save_processed_face(image, output_path):
    """
    Save a normalized RGB face image.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid image.")

    image_uint8 = (image * 255).clip(0, 255).astype(np.uint8)

    image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)

    success = cv2.imwrite(str(output_path), image_bgr)

    if not success:
        raise IOError(f"Could not save image: {output_path}")

    return output_path

def preprocess_image_array(image):
    """
    Preprocess an RGB image array:
    1. Detect and crop the largest face
    2. Resize face to 224x224
    3. Normalize pixel values to 0-1
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid image.")

    face = detect_and_crop_face(image)

    resized_face = resize_face(face)

    normalized_face = normalize_image(resized_face)

    return normalized_face