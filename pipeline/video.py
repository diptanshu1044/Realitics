import cv2
import numpy as np


def extract_frames(
    video_path,
    sample_fps=5,
    max_frames=150
):
    """
    Extract uniformly sampled video frames.

    Returns:
        frames: list of BGR OpenCV images
        timestamps: timestamp for every frame
        fps: original video FPS
        duration: video duration
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    duration = total_frames / fps

    # Number of frames to skip
    step = max(int(fps / sample_fps), 1)

    frames = []
    timestamps = []

    frame_index = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_index % step == 0:

            timestamp = frame_index / fps

            frames.append(frame)
            timestamps.append(timestamp)

            if len(frames) >= max_frames:
                break

        frame_index += 1

    cap.release()

    return frames, timestamps, fps, duration