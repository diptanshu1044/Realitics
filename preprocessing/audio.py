"""
preprocessing/audio.py — Audio CNN preprocessing.

Extracts 16 kHz mono audio from a video and computes normalised
mel-spectrograms for 3-second chunks, exactly as in the training notebook.

These functions are ONLY for the Audio CNN.
Do NOT use them for SyncNet — see preprocessing/lipsync.py.
"""

import logging
import os
import subprocess
import tempfile
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Audio extraction from video
# ─────────────────────────────────────────────────────────────────────────────


def extract_audio_from_video(
    video_path: str,
    sample_rate: int = 16000,
) -> Optional[np.ndarray]:
    """
    Extract mono audio from a video file using FFmpeg.

    Returns:
        numpy float32 waveform at the given sample_rate, or None if the
        video has no audio track or extraction fails.
    """
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-loglevel", "error",
                "-i", video_path,
                "-vn",
                "-ac", "1",
                "-ar", str(sample_rate),
                "-f", "f32le",
                "-",
            ],
            capture_output=True,
            check=True,
        )
    except FileNotFoundError:
        raise EnvironmentError(
            "ffmpeg not found. Install FFmpeg and ensure it is on your PATH."
        )
    except subprocess.CalledProcessError as e:
        stderr = e.stderr.decode(errors="replace")
        if "no audio" in stderr.lower() or "audio stream" in stderr.lower():
            logger.info("No audio track found in '%s'", video_path)
        else:
            logger.warning("FFmpeg extraction failed for '%s': %s", video_path, stderr)
        return None

    raw = result.stdout
    if len(raw) == 0:
        logger.info("Empty audio output for '%s' (silent or no track)", video_path)
        return None

    waveform = np.frombuffer(raw, dtype=np.float32).copy()
    logger.info(
        "Extracted %.2f s of audio from '%s'",
        len(waveform) / sample_rate, video_path,
    )
    return waveform


# ─────────────────────────────────────────────────────────────────────────────
#  Mel-spectrogram for Audio CNN chunks
# ─────────────────────────────────────────────────────────────────────────────


def _compute_mel_spectrogram_classifier(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
    f_min: float = 20.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    """
    Compute mel-spectrogram for Audio CNN exactly matching the training notebook:

        torchaudio.transforms.MelSpectrogram(...)
        torchaudio.transforms.AmplitudeToDB()
        normalise: (mel - mean) / (std + 1e-6)

    Returns:
        numpy array of shape [1, n_mels, time_steps]  (channel-first, float32)
    """
    try:
        import torch
        import torchaudio
    except ImportError:
        raise ImportError("torchaudio is required. Install with: pip install torchaudio")

    wav = torch.from_numpy(waveform).unsqueeze(0)   # [1, samples]

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
    )
    db_transform = torchaudio.transforms.AmplitudeToDB()

    mel = mel_transform(wav)          # [1, n_mels, time]
    mel = db_transform(mel)

    # Per-spectrogram normalisation (same as dataset __getitem__)
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)

    return mel.numpy()   # [1, n_mels, time]


def split_audio_into_chunks(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    chunk_duration: int = 3,
) -> List[Tuple[float, float, np.ndarray]]:
    """
    Split a waveform into non-overlapping chunks.

    Returns:
        list of (start_sec, end_sec, chunk_waveform)
    """
    chunk_samples = chunk_duration * sample_rate
    n_full_chunks = len(waveform) // chunk_samples
    chunks = []

    for i in range(n_full_chunks):
        start_sample = i * chunk_samples
        end_sample   = start_sample + chunk_samples
        chunk = waveform[start_sample:end_sample]
        start_sec = i * chunk_duration
        end_sec   = start_sec + chunk_duration
        chunks.append((start_sec, end_sec, chunk))

    # Handle last partial chunk by zero-padding
    remainder = len(waveform) % chunk_samples
    if remainder > 0:
        tail = waveform[n_full_chunks * chunk_samples:]
        padded = np.zeros(chunk_samples, dtype=np.float32)
        padded[:len(tail)] = tail
        start_sec = n_full_chunks * chunk_duration
        end_sec   = start_sec + chunk_duration
        chunks.append((start_sec, end_sec, padded))

    return chunks


def preprocess_audio_for_classifier(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    chunk_duration: int = 3,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
    f_min: float = 20.0,
    f_max: float = 8000.0,
) -> List[Tuple[float, float, np.ndarray]]:
    """
    Prepare all audio chunks for the Audio CNN.

    Returns:
        list of (start_sec, end_sec, mel_array) where mel_array is
        [1, n_mels, time_steps] float32.
    """
    chunks = split_audio_into_chunks(waveform, sample_rate, chunk_duration)
    results = []
    for start_sec, end_sec, chunk_wav in chunks:
        mel = _compute_mel_spectrogram_classifier(
            chunk_wav, sample_rate, n_fft, hop_length, n_mels, f_min, f_max
        )
        results.append((start_sec, end_sec, mel))
    return results
