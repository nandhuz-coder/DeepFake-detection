import math
from pathlib import Path

import cv2
import numpy as np

from AI_Model.preprocessing.preprocess import (
    detect_and_crop_face,
    normalize_image,
    resize_face,
)


def open_video(video_path: str | Path) -> cv2.VideoCapture:
    """Open a video file and validate that it can be read."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Unable to open video: {video_path}")

    return cap


def get_video_info(cap: cv2.VideoCapture) -> dict[str, int | float]:
    """Extract and validate basic metadata from an opened video."""
    if not cap.isOpened():
        raise ValueError("Video is not open.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0:
        raise ValueError("Video contains no readable frames.")
    if fps <= 0:
        raise ValueError("Invalid video FPS.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video dimensions: {width}x{height}.")

    return {
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": total_frames / fps,
    }


def extract_frames(
    video_path: str | Path,
    frame_interval: int = 30,
    max_frames: int | None = 30,
) -> list[np.ndarray]:
    """
    Extract RGB uint8 frames from a video at regular intervals, stopping once
    `max_frames` have been collected to cap memory usage.
    """
    if isinstance(frame_interval, bool) or not isinstance(frame_interval, int) or frame_interval <= 0:
        raise ValueError("frame_interval must be a positive integer.")
    if max_frames is not None:
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames <= 0:
            raise ValueError("max_frames must be None or a positive integer.")

    cap = open_video(video_path)
    frames: list[np.ndarray] = []
    frame_index = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            if frame_index % frame_interval == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if max_frames is not None and len(frames) >= max_frames:
                    break

            frame_index += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError("No frames could be extracted from the video.")

    return frames


def save_frames(frames: list[np.ndarray], output_dir: str | Path) -> list[str]:
    """Validate and save extracted RGB uint8 frames as JPG images."""
    if not frames:
        raise ValueError("No frames provided to save.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[str] = []
    for index, frame in enumerate(frames):
        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                f"Frame at index {index} must be a non-empty uint8 RGB array of shape (H, W, 3)."
            )

        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        output_path = output_dir / f"frame_{index:05d}.jpg"
        if cv2.imwrite(str(output_path), frame_bgr):
            saved_paths.append(str(output_path))

    if not saved_paths:
        raise IOError(f"Failed to save any frames to {output_dir}.")

    return saved_paths


def preprocess_video(
    video_path: str | Path,
    frame_interval: int = 30,
    max_frames: int | None = 30,
    margin: float = 0.25,
    fallback_to_full: bool = True,
    size: tuple[int, int] = (224, 224),
) -> tuple[list[np.ndarray], int]:
    """
    Extract video frames and preprocess detected faces.
    Defaults to fallback_to_full=True to match DeepfakeDataset and preprocess.py;
    pass fallback_to_full=False to skip frames where no face is detected.

    Returns:
        (processed_faces, skipped_frames)

    Raises:
        ValueError: If configuration is invalid or if no frames could be preprocessed.
    """
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(float(margin))
        or float(margin) < 0.0
    ):
        raise ValueError("margin must be a finite non-negative number.")

    if (
        not isinstance(size, (tuple, list))
        or len(size) != 2
        or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in size)
    ):
        raise ValueError(
            "size must be a (width, height) tuple of two positive integers."
        )

    validated_size = (int(size[0]), int(size[1]))

    frames = extract_frames(
        video_path, frame_interval=frame_interval, max_frames=max_frames
    )

    processed_faces: list[np.ndarray] = []
    skipped_frames = 0

    for frame in frames:
        try:
            face = detect_and_crop_face(
                frame, margin=margin, fallback_to_full=fallback_to_full
            )
            resized_face = resize_face(face, size=validated_size)
            normalized_face = normalize_image(resized_face)
            processed_faces.append(normalized_face)
        except (ValueError, cv2.error):
            skipped_frames += 1

    if not processed_faces:
        raise ValueError(
            f"No faces could be preprocessed from the video "
            f"(all {skipped_frames} extracted frames were skipped)."
        )

    return processed_faces, skipped_frames