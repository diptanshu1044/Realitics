"""
preprocessing/face.py — Face detection and preprocessing via MTCNN.

MTCNN configuration matches the training notebook exactly:
    MTCNN(image_size=299, margin=20, keep_all=False, post_process=True)

post_process=True normalises the face crop to [-1, 1], which is the
range expected by Xception41 in the training notebook.
"""

import logging
from typing import List, Optional, Tuple

import torch
from PIL import Image

logger = logging.getLogger(__name__)


def build_mtcnn(device: str = "cpu"):
    """Construct the MTCNN face detector with training-notebook settings."""
    try:
        from facenet_pytorch import MTCNN
    except ImportError:
        raise ImportError(
            "facenet-pytorch is required for face detection. "
            "Install with: pip install facenet-pytorch"
        )
    return MTCNN(
        image_size=299,
        margin=20,
        keep_all=False,
        post_process=True,   # output normalised to [-1, 1]
        device=device,
    )


def detect_faces(
    frames: List[Image.Image],
    detector,
) -> Tuple[List[Optional[torch.Tensor]], List[int]]:
    """
    Run MTCNN on a list of PIL frames.

    Args:
        frames   : list of PIL RGB images
        detector : MTCNN instance from build_mtcnn()

    Returns:
        faces        : list of [3, 299, 299] tensors (None where detection failed)
        failed_idxs  : indices of frames where no face was detected
    """
    faces: List[Optional[torch.Tensor]] = []
    failed_idxs: List[int] = []

    for i, frame in enumerate(frames):
        try:
            face = detector(frame)   # returns [3, 299, 299] or None
        except Exception as exc:
            logger.warning("MTCNN failed on frame %d: %s", i, exc)
            face = None

        if face is None:
            failed_idxs.append(i)
            logger.debug("No face detected in frame %d", i)

        faces.append(face)

    n_ok = len(faces) - len(failed_idxs)
    logger.info(
        "Face detection: %d/%d frames with a valid face (%d failed)",
        n_ok, len(frames), len(failed_idxs),
    )
    return faces, failed_idxs
