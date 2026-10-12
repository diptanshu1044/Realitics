"""
inference/audio.py — Audio CNN inference.

Runs the trained Audio CNN on all 3-second mel-spectrogram chunks
and aggregates the per-chunk results into a structured evidence object.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@torch.no_grad()
def run_audio_cnn_on_chunks(
    chunks: List[Tuple[float, float, np.ndarray]],
    audio_cnn_model,
    device: str,
    batch_size: int = 16,
) -> List[Dict]:
    """
    Run Audio CNN on all mel-spectrogram chunks.

    Args:
        chunks         : list of (start_sec, end_sec, mel_array [1, n_mels, T])
        audio_cnn_model: AudioCNN in eval mode
        device         : "cuda" or "cpu"

    Returns:
        list of {start, end, fake_score}
    """
    results = []

    for start_idx in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start_idx : start_idx + batch_size]

        mels  = [c[2] for c in batch_chunks]    # list of [1, n_mels, T]
        batch = torch.from_numpy(np.stack(mels)).float().to(device)

        logits = audio_cnn_model(batch)                        # [B, 2]
        probs  = F.softmax(logits, dim=1)[:, 1].cpu().numpy()  # fake probability

        for i, (start_s, end_s, _) in enumerate(batch_chunks):
            results.append({
                "start": float(start_s),
                "end":   float(end_s),
                "fake_score": float(probs[i]),
            })

    return results


def run_audio_pipeline(
    waveform: Optional[np.ndarray],
    audio_cnn_model,
    device: str,
    sample_rate: int = 16000,
    chunk_duration: int = 3,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
    f_min: float = 20.0,
    f_max: float = 8000.0,
    suspicious_threshold: float = 0.55,
) -> Dict:
    """
    Run the full audio pipeline and return a structured evidence dict.

    Returns:
        {
            "available": bool,
            "fake_score": float or None,      # mean across all chunks
            "fake_score_median": float or None,
            "segments_analyzed": int,
            "segments_suspicious": int,
            "highest_scoring_segment": dict or None,
            "segments": list[dict],
            "severity": "high" | "medium" | "low" | "unavailable",
            "error": str or None,
        }
    """
    import config

    base = {
        "available": False,
        "fake_score": None,
        "fake_score_median": None,
        "segments_analyzed": 0,
        "segments_suspicious": 0,
        "highest_scoring_segment": None,
        "segments": [],
        "severity": "unavailable",
        "error": None,
    }

    if waveform is None:
        base["error"] = "No audio track present in the video."
        logger.info("Audio pipeline: no audio available.")
        return base

    from preprocessing.audio import preprocess_audio_for_classifier

    logger.info("Preprocessing audio into %d-second chunks...", chunk_duration)
    chunks = preprocess_audio_for_classifier(
        waveform, sample_rate, chunk_duration,
        n_fft, hop_length, n_mels, f_min, f_max,
    )

    if not chunks:
        base["error"] = "Audio too short to form even one chunk."
        base["available"] = True   # audio exists but too short
        logger.warning("Audio pipeline: audio too short for chunking.")
        return base

    logger.info("Running Audio CNN on %d chunk(s)...", len(chunks))
    segment_results = run_audio_cnn_on_chunks(chunks, audio_cnn_model, device)

    scores = [r["fake_score"] for r in segment_results]
    mean_score   = float(np.mean(scores))
    median_score = float(np.median(scores))
    n_suspicious = sum(1 for s in scores if s >= suspicious_threshold)
    best_seg     = max(segment_results, key=lambda r: r["fake_score"])

    # Severity
    if mean_score >= config.AUDIO_HIGH_THRESHOLD:
        severity = "high"
    elif mean_score >= config.AUDIO_MEDIUM_THRESHOLD:
        severity = "medium"
    else:
        severity = "low"

    base.update({
        "available": True,
        "fake_score": mean_score,
        "fake_score_median": median_score,
        "segments_analyzed": len(segment_results),
        "segments_suspicious": n_suspicious,
        "highest_scoring_segment": best_seg,
        "segments": segment_results,
        "severity": severity,
    })

    logger.info(
        "Audio: mean_score=%.4f, median=%.4f, suspicious=%d/%d, severity=%s",
        mean_score, median_score, n_suspicious, len(segment_results), severity,
    )
    return base
