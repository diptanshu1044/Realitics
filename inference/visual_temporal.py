"""
inference/visual_temporal.py — Xception feature extraction + BiLSTM inference.

Pipeline:
    face_crops (list of [3,299,299] tensors)
        → batch through Xception41
        → 2048-D feature vectors
        → build_feature_sequence()  → [1, T, 2048]
        → BiLSTM
        → sigmoid(logit) = visual_temporal_fake_score

IMPORTANT:
    - Xception is a feature extractor, NOT the final classifier.
    - BiLSTM is the trained temporal classifier.
    - Do NOT average frame-level scores and call that the result.
    - The BiLSTM fake score IS the primary visual/temporal evidence.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Sequence construction  (matching training notebook)
# ─────────────────────────────────────────────────────────────────────────────


def build_feature_sequence(
    features: np.ndarray,
    max_frames: int = 30,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pad/truncate an [T, 2048] feature array to [1, max_frames, 2048] and
    return the true length, exactly as the training notebook's dataset did:

        features = torch.from_numpy(np.load(...)).float()[:max_frames]
        if length < max_frames:
            pad = torch.zeros(max_frames - length, 2048)
            features = torch.cat([features, pad], dim=0)

    Args:
        features   : numpy array [T, 2048]
        max_frames : sequence length used during training

    Returns:
        seq     : [1, max_frames, 2048] float tensor (batch dim=1)
        length  : [1] int tensor – true unpadded length
    """
    feat = torch.from_numpy(features).float()[:max_frames]   # truncate
    true_len = feat.shape[0]

    if true_len < max_frames:
        pad  = torch.zeros(max_frames - true_len, feat.shape[1])
        feat = torch.cat([feat, pad], dim=0)

    seq    = feat.unsqueeze(0)                          # [1, max_frames, 2048]
    length = torch.tensor([true_len], dtype=torch.long) # [1]
    return seq, length


# ─────────────────────────────────────────────────────────────────────────────
#  Xception feature extraction (batched)
# ─────────────────────────────────────────────────────────────────────────────


@torch.no_grad()
def extract_xception_features(
    valid_faces: List[torch.Tensor],
    xception_model,
    device: str,
    batch_size: int = 16,
) -> Optional[np.ndarray]:
    """
    Batch-process face crops through Xception41 to obtain 2048-D features.

    Args:
        valid_faces   : list of [3, 299, 299] tensors (no Nones)
        xception_model: XceptionFeatureExtractor in eval mode
        device        : "cuda" or "cpu"
        batch_size    : number of faces to process at once

    Returns:
        numpy array [N, 2048] or None if no faces.
    """
    if not valid_faces:
        return None

    all_features = []
    for start in range(0, len(valid_faces), batch_size):
        batch = torch.stack(valid_faces[start : start + batch_size]).to(device)
        feats = xception_model(batch).cpu().numpy()
        all_features.append(feats)

    return np.concatenate(all_features, axis=0)   # [N, 2048]


# ─────────────────────────────────────────────────────────────────────────────
#  BiLSTM inference
# ─────────────────────────────────────────────────────────────────────────────


@torch.no_grad()
def run_bilstm(
    features: np.ndarray,
    bilstm_model,
    device: str,
    max_frames: int = 30,
) -> float:
    """
    Run the BiLSTM on a [T, 2048] feature array and return the fake probability.

    Args:
        features     : numpy [T, 2048]
        bilstm_model : DeepfakeBiLSTM in eval mode
        device       : "cuda" or "cpu"
        max_frames   : sequence length used at training time

    Returns:
        fake_score : float in [0, 1]
    """
    seq, length = build_feature_sequence(features, max_frames)
    seq    = seq.to(device)
    length = length.to(device)

    logit = bilstm_model(seq, length)   # [1]
    score = torch.sigmoid(logit).item()
    return float(score)


# ─────────────────────────────────────────────────────────────────────────────
#  Full visual-temporal evidence object
# ─────────────────────────────────────────────────────────────────────────────


def run_visual_temporal_pipeline(
    frames,           # list of PIL RGB images (all frames, including None-face ones)
    face_tensors,     # list of Optional[torch.Tensor] [3,299,299]
    failed_idxs,      # list[int] – indices where face detection failed
    timestamps,       # list[float] – timestamp for each frame
    xception_model,
    bilstm_model,
    device: str,
    max_frames: int = 30,
    batch_size: int = 16,
) -> Dict:
    """
    Run the complete visual-temporal pipeline and return a structured evidence dict.

    Returns:
        {
            "available": bool,
            "fake_score": float or None,
            "frames_sampled": int,
            "faces_detected": int,
            "faces_failed": int,
            "feature_dimension": 2048,
            "sequence_length": int,
            "timestamps": list[float],
            "severity": "high" | "medium" | "low" | "unavailable",
            "error": str or None,
        }
    """
    import config

    n_sampled  = len(frames)
    n_failed   = len(failed_idxs)
    n_detected = n_sampled - n_failed

    base = {
        "available": False,
        "fake_score": None,
        "frames_sampled": n_sampled,
        "faces_detected": n_detected,
        "faces_failed": n_failed,
        "feature_dimension": 2048,
        "sequence_length": 0,
        "timestamps": [t for i, t in enumerate(timestamps) if i not in set(failed_idxs)],
        "severity": "unavailable",
        "error": None,
    }

    valid_faces = [f for f in face_tensors if f is not None]

    if not valid_faces:
        base["error"] = "No valid face crops available for feature extraction."
        logger.warning("Visual-temporal: no valid faces detected.")
        return base

    if len(valid_faces) < 2:
        base["error"] = "Too few valid face crops for reliable temporal analysis."
        logger.warning("Visual-temporal: only %d valid face(s) — insufficient.", len(valid_faces))
        return base

    # Feature extraction
    logger.info("Extracting Xception features from %d face crops...", len(valid_faces))
    features = extract_xception_features(valid_faces, xception_model, device, batch_size)

    if features is None or features.shape[0] == 0:
        base["error"] = "Xception feature extraction returned empty result."
        return base

    # BiLSTM inference
    logger.info("Running BiLSTM on feature sequence [%d, %d]...", features.shape[0], features.shape[1])
    fake_score = run_bilstm(features, bilstm_model, device, max_frames)

    # Severity classification
    if fake_score >= config.VISUAL_HIGH_THRESHOLD:
        severity = "high"
    elif fake_score >= config.VISUAL_MEDIUM_THRESHOLD:
        severity = "medium"
    else:
        severity = "low"

    base.update({
        "available": True,
        "fake_score": fake_score,
        "sequence_length": min(features.shape[0], max_frames),
        "severity": severity,
    })

    logger.info(
        "Visual-temporal: fake_score=%.4f, severity=%s", fake_score, severity
    )
    return base
