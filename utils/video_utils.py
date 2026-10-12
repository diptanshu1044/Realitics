"""
utils/video_utils.py — Convenience wrappers around video I/O.
"""

import cv2
import os


def video_exists(path: str) -> bool:
    """Return True if the path points to an existing, openable video file."""
    if not os.path.isfile(path):
        return False
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened()
    cap.release()
    return ok
