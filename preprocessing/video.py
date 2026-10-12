"""
preprocessing/video.py — Frame extraction from a video file.

Samples frames at a fixed interval (every FRAME_INTERVAL-th frame)
up to MAX_FRAMES, exactly matching the training notebook convention.
"""

import logging
import os
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def get_video_metadata(video_path: str) -> dict:
    """
    Return basic metadata for the video without reading all frames.

    Raises:
        ValueError: if the video cannot be opened.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0.0

    cap.release()

    return {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration": duration,
    }


def extract_frames(
    video_path: str,
    frame_interval: int = 20,
    max_frames: int = 30,
) -> Tuple[List[Image.Image], List[float]]:
    """
    Extract uniformly sampled frames from a video, identical to the training
    notebook's extract_frames() function.

    Args:
        video_path     : path to the video file
        frame_interval : take every Nth frame  (training used 20)
        max_frames     : maximum number of frames to collect (training used 30)

    Returns:
        frames     : list of PIL RGB images
        timestamps : list of timestamps (seconds) for each frame
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    frames: List[Image.Image] = []
    timestamps: List[float] = []
    frame_number = 0

    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number % frame_interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil  = Image.fromarray(rgb)
            timestamp = frame_number / fps
            frames.append(pil)
            timestamps.append(timestamp)

        frame_number += 1

    cap.release()

    logger.info(
        "Extracted %d frames from '%s' (interval=%d, max=%d)",
        len(frames), video_path, frame_interval, max_frames,
    )
    return frames, timestamps
