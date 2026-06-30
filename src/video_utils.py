from pathlib import Path
from typing import Generator, Tuple

import cv2


def save_uploaded_file(uploaded_file, output_folder: Path) -> Path:
    """
    Streamlit uploaded files are file-like objects.
    OpenCV VideoCapture works best with a real file path, so the video is saved
    to disk before processing.
    """
    output_folder.mkdir(parents=True, exist_ok=True)

    safe_name = uploaded_file.name.replace(" ", "_")
    output_path = output_folder / safe_name

    with open(output_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    return output_path


def get_video_info(video_path: Path) -> dict:
    """
    Read basic video metadata.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("OpenCV could not open the video file.")

    info = {
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }

    cap.release()
    return info


def sampled_frames(
    video_path: Path,
    frame_step: int,
    max_frames: int,
) -> Generator[Tuple[int, object], None, None]:
    """
    Yield sampled frames from a video.

    Example: frame_step=15 means FailScope processes frame 15, 30, 45, etc.
    """
    if frame_step < 1:
        frame_step = 1

    if max_frames < 1:
        max_frames = 1

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("OpenCV could not open the video file.")

    frame_number = 0
    processed_count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        if frame_number % frame_step != 0:
            continue

        processed_count += 1
        yield frame_number, frame

        if processed_count >= max_frames:
            break

    cap.release()
