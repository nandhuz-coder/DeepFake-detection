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