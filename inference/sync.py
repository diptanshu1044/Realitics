"""
inference/sync.py — SyncNet audio-visual synchronisation analysis.

SyncNet is NOT a deepfake classifier. It measures the alignment between
mouth movement and speech. The evidence is reported as a synchronisation
score, not directly as a fake probability.

Method:
    1. Extract all mouth-region frames and Wav2Lip-style mel-spectrogram.
    2. For each offset in [SYNC_OFFSET_MIN … SYNC_OFFSET_MAX]:
         shift the audio window by that many frames, compute cosine similarity.
    3. Report score_at_zero, best_score, best_offset, confidence.
    4. confidence = score_at_zero − median(all_offset_scores)
       Positive → audio/video are well-aligned at zero offset (typical for real).
       Low/negative → alignment is poor (potentially suspicious).
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


@torch.no_grad()
def _cosine_at_offset(
    mouth_frames: List[np.ndarray],
    mel: np.ndarray,
    fps: float,
    offset: int,
    syncnet_model,
    device: str,
    win: int = 5,
    mel_steps: int = 16,
    mel_sr: float = 80.0,
    face_size: int = 96,
    max_windows: int = 50,
) -> Optional[float]:
    """
    Compute mean cosine similarity for a given temporal offset.

    offset > 0 → audio is shifted forward (audio leads video)
    offset < 0 → audio is shifted backward (audio lags video)
    """
    from preprocessing.lipsync import build_sync_windows

    def mel_idx(fi: int) -> int:
        return int(round(mel_sr * fi / fps))

    n_frames = len(mouth_frames)
    cos_scores = []

    # Sample evenly up to max_windows to keep inference fast
    step = max(1, (n_frames - win) // max_windows)
    for i in range(0, n_frames - win, step):
        m0 = mel_idx(i) + offset
        m1 = m0 + mel_steps
        if m0 < 0 or m1 > len(mel):
            continue

        # Video window: [WIN*3, H, W] uint8
        v_stack = np.stack(mouth_frames[i : i + win])
        v_win   = v_stack.transpose(0, 3, 1, 2).reshape(win * 3, v_stack.shape[1], v_stack.shape[2])
        v_t     = torch.from_numpy(v_win.astype(np.float32)).unsqueeze(0).to(device)

        # Audio window: [1, 80, MEL_STEPS]
        a_chunk = mel[m0:m1].astype(np.float32).T     # [80, mel_steps]
        a_t     = torch.from_numpy(a_chunk[np.newaxis, :, :]).unsqueeze(0).to(device)

        _, cos = syncnet_model(v_t, a_t)
        cos_scores.append(cos.item())

    if not cos_scores:
        return None
    return float(np.mean(cos_scores))


def run_sync_pipeline(
    video_path: str,
    syncnet_model,
    device: str,
    offset_min: int = -15,
    offset_max: int = +15,
    win: int = 5,
    mel_steps: int = 16,
    mel_sr: float = 80.0,
    face_size: int = 96,
    max_windows: int = 50,
    good_confidence: float = 0.10,
    bad_confidence: float  = -0.05,
) -> Dict:
    """
    Run the SyncNet synchronisation analysis and return a structured evidence dict.

    Returns:
        {
            "available": bool,
            "score_at_zero": float or None,
            "best_score": float or None,
            "best_offset": int or None,
            "median_offset_score": float or None,
            "confidence": float or None,
            "offset_curve": dict,   # {offset: score}
            "sync_quality": "GOOD" | "MODERATE" | "POOR" | "UNAVAILABLE",
            "severity": "low" | "medium" | "high" | "unavailable",
            "error": str or None,
        }
    """
    from preprocessing.lipsync import extract_mouth_frames, extract_syncnet_audio, _syncnet_melspec

    base = {
        "available": False,
        "score_at_zero": None,
        "best_score": None,
        "best_offset": None,
        "median_offset_score": None,
        "confidence": None,
        "offset_curve": {},
        "sync_quality": "UNAVAILABLE",
        "severity": "unavailable",
        "error": None,
    }

    # Extract mouth frames
    logger.info("Extracting mouth-region frames for SyncNet...")
    mouth_frames, fps = extract_mouth_frames(video_path, face_size)

    if len(mouth_frames) < win + 2:
        base["error"] = "Too few frames for SyncNet analysis."
        logger.warning("SyncNet: insufficient frames (%d < %d).", len(mouth_frames), win + 2)
        return base

    # Extract audio
    logger.info("Extracting SyncNet audio...")
    waveform = extract_syncnet_audio(video_path)
    if waveform is None or len(waveform) == 0:
        base["error"] = "No audio available for SyncNet synchronisation analysis."
        logger.info("SyncNet: no audio — skipping.")
        return base

    # Compute SyncNet mel-spectrogram
    try:
        mel = _syncnet_melspec(waveform).astype(np.float32)   # (steps, 80)
    except Exception as e:
        base["error"] = f"SyncNet mel-spectrogram failed: {e}"
        logger.warning("SyncNet mel-spec error: %s", e)
        return base

    if len(mel) < mel_steps + 2:
        base["error"] = "Audio too short for SyncNet analysis."
        return base

    # Sweep offsets
    logger.info(
        "Running SyncNet offset sweep [%d … %d]...", offset_min, offset_max
    )
    offset_curve = {}
    for offset in range(offset_min, offset_max + 1):
        score = _cosine_at_offset(
            mouth_frames, mel, fps, offset, syncnet_model, device,
            win, mel_steps, mel_sr, face_size, max_windows,
        )
        if score is not None:
            offset_curve[offset] = score

    if not offset_curve:
        base["error"] = "No valid windows found during SyncNet offset sweep."
        return base

    all_scores        = list(offset_curve.values())
    score_at_zero     = offset_curve.get(0, float(np.median(all_scores)))
    best_offset       = max(offset_curve, key=offset_curve.get)
    best_score        = offset_curve[best_offset]
    median_score      = float(np.median(all_scores))
    confidence        = score_at_zero - median_score

    # Interpret
    if confidence >= good_confidence:
        sync_quality = "GOOD"
        severity     = "low"
    elif confidence <= bad_confidence:
        sync_quality = "POOR"
        severity     = "high"
    else:
        sync_quality = "MODERATE"
        severity     = "medium"

    base.update({
        "available": True,
        "score_at_zero": float(score_at_zero),
        "best_score": float(best_score),
        "best_offset": int(best_offset),
        "median_offset_score": float(median_score),
        "confidence": float(confidence),
        "offset_curve": {str(k): float(v) for k, v in offset_curve.items()},
        "sync_quality": sync_quality,
        "severity": severity,
    })

    logger.info(
        "SyncNet: score_at_zero=%.4f, confidence=%.4f, quality=%s",
        score_at_zero, confidence, sync_quality,
    )
    return base
