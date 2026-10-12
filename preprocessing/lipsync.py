"""
preprocessing/lipsync.py — SyncNet-specific preprocessing.

IMPORTANT: This is a SEPARATE preprocessing pipeline from audio.py.
Do not mix these functions with the Audio CNN preprocessing.

SyncNet preprocessing matches the training notebook exactly:
    Video : resize face to 96×96, take lower half → 48×96 mouth region
    Audio : pre-emphasis → STFT → mel (n_fft=800, hop=200, n_mels=80,
            fmin=55, fmax=7600) → dB → clip and scale to [-4, 4]

Window sizes:
    Video : WIN=5 frames
    Audio : MEL_T=16 mel steps (≈ 0.2 s at MEL_SR=80 steps/s)
"""

import logging
import subprocess
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Audio: Wav2Lip-style mel-spectrogram (NOT the same as Audio CNN)
# ─────────────────────────────────────────────────────────────────────────────


def _syncnet_melspec(waveform: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    Compute Wav2Lip-style mel-spectrogram from the SyncNet training notebook:

        pre-emphasis filter  [1, -0.97]
        STFT  n_fft=800, hop=200, win=800
        mel   80 bands, fmin=55, fmax=7600
        dB    20*log10(max(1e-5, M)) - 20
        clip  np.clip((M + 100) / 100 * 8 - 4, -4, 4)

    Returns:
        (steps, 80) float32  — same layout as training notebook
    """
    try:
        import librosa
        from scipy import signal as scipy_signal
    except ImportError:
        raise ImportError(
            "librosa and scipy are required for SyncNet preprocessing. "
            "Install with: pip install librosa scipy"
        )

    # Pre-emphasis
    wav = scipy_signal.lfilter([1, -0.97], [1], waveform).astype(np.float32)

    # STFT → power spectrum
    S = np.abs(librosa.stft(wav, n_fft=800, hop_length=200, win_length=800))

    # Mel filter-bank
    mel_fb = librosa.filters.mel(
        sr=sample_rate, n_fft=800, n_mels=80, fmin=55, fmax=7600
    )
    M = mel_fb @ S   # [80, steps]

    # dB and clip/scale
    M = 20 * np.log10(np.maximum(1e-5, M)) - 20
    M = np.clip((M + 100) / 100 * 8 - 4, -4, 4)

    return M.T.astype(np.float16)   # (steps, 80)


def extract_syncnet_audio(video_path: str) -> Optional[np.ndarray]:
    """
    Extract raw 16 kHz mono audio bytes for SyncNet preprocessing.

    Returns:
        float32 numpy waveform or None if no audio.
    """
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-loglevel", "error",
                "-i", video_path,
                "-vn", "-ac", "1", "-ar", "16000",
                "-f", "f32le", "-",
            ],
            capture_output=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        logger.warning("SyncNet audio extraction failed for '%s': %s", video_path, e)
        return None

    raw = result.stdout
    if not raw:
        return None

    return np.frombuffer(raw, dtype=np.float32).copy()


# ─────────────────────────────────────────────────────────────────────────────
#  Video: mouth-region frame extraction for SyncNet
# ─────────────────────────────────────────────────────────────────────────────


def extract_mouth_frames(
    video_path: str,
    face_size: int = 96,
) -> Tuple[List[np.ndarray], float]:
    """
    Extract all frames from the video, resize each to face_size×face_size,
    take the lower half (mouth region) → [face_size//2, face_size, 3] RGB.

    Matches the training notebook:
        f = cv2.resize(f, (FACE, FACE), interpolation=cv2.INTER_AREA)
        fr.append(f[FACE//2:, :, ::-1])   # lower half, BGR→RGB

    Returns:
        mouth_frames : list of uint8 numpy arrays [face_size//2, face_size, 3]
        fps          : video FPS
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning("Could not open video for SyncNet: '%s'", video_path)
        return [], 25.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    mouth_frames: List[np.ndarray] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        resized = cv2.resize(frame, (face_size, face_size), interpolation=cv2.INTER_AREA)
        mouth   = resized[face_size // 2:, :, ::-1].copy()   # lower half, BGR→RGB
        mouth_frames.append(mouth)

    cap.release()
    logger.info(
        "Extracted %d mouth-region frames from '%s'", len(mouth_frames), video_path
    )
    return mouth_frames, fps


# ─────────────────────────────────────────────────────────────────────────────
#  Build aligned (video, audio) window pairs
# ─────────────────────────────────────────────────────────────────────────────


def build_sync_windows(
    mouth_frames: List[np.ndarray],
    mel: np.ndarray,
    fps: float,
    win: int = 5,
    mel_steps: int = 16,
    mel_sr: float = 80.0,
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """
    Build aligned (video_window, audio_window, frame_index) triples.

    Video window : WIN consecutive mouth frames stacked as
                   [WIN*3, face//2, face] uint8
    Audio window : mel[m0 : m0+MEL_T] reshaped to [1, 80, MEL_T] float32

    Returns list of (video_window, audio_window, frame_index).
    """

    def mel_idx(frame_i: int) -> int:
        return int(round(mel_sr * frame_i / fps))

    windows = []
    n_frames = len(mouth_frames)
    hi = n_frames - win

    for i in range(0, hi + 1):
        m0 = mel_idx(i)
        m1 = m0 + mel_steps
        if m1 > len(mel):
            break

        # Stack WIN frames: [WIN, H, W, 3] → [WIN*3, H, W]
        v_stack = np.stack(mouth_frames[i : i + win])           # [5, 48, 96, 3]
        v_win   = np.ascontiguousarray(v_stack)                 # uint8
        # Rearrange to [WIN*3, 48, 96] (CHW layout expected by model)
        v_win_chw = v_stack.transpose(0, 3, 1, 2).reshape(win * 3, v_stack.shape[1], v_stack.shape[2])

        # Audio window: [mel_steps, 80] → [1, 80, mel_steps]
        a_chunk = mel[m0:m1].astype(np.float32).T           # [80, mel_steps]
        a_win   = a_chunk[np.newaxis, :, :]                  # [1, 80, mel_steps]

        windows.append((v_win_chw, a_win, i))

    return windows
