import cv2
from pathlib import Path

from AI_Model.preprocessing.preprocess import (
    detect_and_crop_face,
    resize_face,
    normalize_image
)

def open_video(video_path: str):
    """
    Open a video file and validate that it can be read.

    Args:
        video_path: Path to the video file.

    Returns:
        OpenCV VideoCapture object.

    Raises:
        FileNotFoundError: If the video does not exist.
        ValueError: If the video cannot be opened.
    """

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Unable to open video: {video_path}")

    return cap

def get_video_info(cap):
    """
    Extract basic information from an opened video.
    """

    if not cap.isOpened():
        raise ValueError("Video is not open.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0:
        raise ValueError("Video contains no readable frames.")

    if fps <= 0:
        raise ValueError("Invalid video FPS.")

    duration = total_frames / fps

    return {
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": duration
    }

def extract_frames(video_path, frame_interval=30):
    """
    Extract frames from a video at regular intervals.

    Args:
        video_path: Path to the input video.
        frame_interval: Extract one frame every N frames.

    Returns:
        List of RGB frames.
    """

    if frame_interval <= 0:
        raise ValueError("Frame interval must be greater than zero.")

    cap = open_video(video_path)

    frames = []
    frame_index = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame_index % frame_interval == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)

            frame_index += 1

    finally:
        cap.release()

    if not frames:
        raise ValueError("No frames could be extracted from the video.")

    return frames


def save_frames(frames, output_dir):
    """
    Save extracted RGB frames as JPG images.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for index, frame in enumerate(frames):
        if frame is None or frame.size == 0:
            continue

        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        output_path = output_dir / f"frame_{index:05d}.jpg"

        success = cv2.imwrite(str(output_path), frame_bgr)

        if success:
            saved_paths.append(str(output_path))

    return saved_paths


def preprocess_video(video_path, frame_interval=30):
    """
    Extract video frames and preprocess detected faces.

    Returns:
        List of normalized face images.
    """

    frames = extract_frames(video_path, frame_interval)

    processed_faces = []
    skipped_frames = 0

    for frame in frames:
        try:
            face = detect_and_crop_face(frame)
            resized_face = resize_face(face)
            normalized_face = normalize_image(resized_face)

            processed_faces.append(normalized_face)

        except ValueError:
            skipped_frames += 1

    return processed_faces, skipped_frames

