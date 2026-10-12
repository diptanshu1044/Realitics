"""
config.py — Realitics central configuration.

All model paths, hyperparameters, and thresholds live here.
"""

import os
import torch

# ─────────────────────────────────────────
#  Device
# ─────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────
#  Checkpoint paths
# ─────────────────────────────────────────

CHECKPOINT_DIR     = os.path.join(os.path.dirname(__file__), "checkpoints")
BILSTM_CHECKPOINT  = os.path.join(CHECKPOINT_DIR, "best_bilstm.pt")
AUDIO_CHECKPOINT   = os.path.join(CHECKPOINT_DIR, "realitics_audio_cnn_v1.pth")
SYNCNET_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "syncnet_best.pt")

# ─────────────────────────────────────────
#  Xception (feature extractor)
# ─────────────────────────────────────────

XCEPTION_MODEL   = "xception41"   # timm model name; num_classes=0 → 2048-D feature
XCEPTION_PRETRAINED = True

# ─────────────────────────────────────────
#  BiLSTM (temporal classifier)
# ─────────────────────────────────────────

BILSTM_INPUT_SIZE  = 2048
BILSTM_HIDDEN_SIZE = 256
BILSTM_NUM_LAYERS  = 2
BILSTM_DROPOUT     = 0.3

# Sequence length used during training
MAX_FRAMES = 30          # frames per video (same value as the training notebook)
FRAME_INTERVAL = 20      # sample every Nth frame from the video (same as training)

# ─────────────────────────────────────────
#  Face detection (MTCNN)
# ─────────────────────────────────────────

FACE_SIZE    = 299       # MTCNN output size = Xception input size
FACE_MARGIN  = 20
MTCNN_KEEP_ALL     = False
MTCNN_POST_PROCESS = True   # normalises to [-1, 1]

# ─────────────────────────────────────────
#  Audio CNN preprocessing
# ─────────────────────────────────────────

AUDIO_SAMPLE_RATE      = 16000
AUDIO_CHUNK_DURATION   = 3       # seconds
AUDIO_N_MELS           = 128
AUDIO_N_FFT            = 1024
AUDIO_HOP_LENGTH       = 256
AUDIO_F_MIN            = 20
AUDIO_F_MAX            = 8000

# ─────────────────────────────────────────
#  SyncNet preprocessing (Wav2Lip-style)
#  DIFFERENT from AudioCNN — do not mix.
# ─────────────────────────────────────────

SYNC_FACE_SIZE    = 96        # resize face to 96×96 before taking lower half
SYNC_WIN          = 5         # video frames per sync window
SYNC_MEL_STEPS    = 16        # mel-spectrogram steps per window
SYNC_MEL_SR       = 80        # mel steps per second  (16 kHz / hop 200)
SYNC_N_FFT        = 800
SYNC_HOP_LENGTH   = 200
SYNC_WIN_LENGTH   = 800
SYNC_N_MELS       = 80
SYNC_F_MIN        = 55
SYNC_F_MAX        = 7600
SYNC_EMB          = 512       # embedding dimension in checkpoint

# Offset sweep range for synchronisation analysis (inclusive)
SYNC_OFFSET_MIN = -15
SYNC_OFFSET_MAX = +15

# ─────────────────────────────────────────
#  Evidence thresholds
# ─────────────────────────────────────────

# Visual-temporal (BiLSTM score)
VISUAL_HIGH_THRESHOLD    = 0.70   # ≥ this → "high" severity
VISUAL_MEDIUM_THRESHOLD  = 0.45   # ≥ this → "medium" severity

# Audio CNN (mean chunk score)
AUDIO_HIGH_THRESHOLD     = 0.65
AUDIO_MEDIUM_THRESHOLD   = 0.40
AUDIO_SUSPICIOUS_SEGMENT_THRESHOLD = 0.55   # a chunk is "suspicious" if its score ≥ this

# SyncNet synchronisation confidence
# confidence = score_at_zero − median(all_offset_scores)
# Positive confidence → mouth movement and speech align well.
# Negative or low confidence → poor alignment.
SYNC_GOOD_CONFIDENCE     = 0.10   # ≥ this → GOOD sync
SYNC_BAD_CONFIDENCE      = -0.05  # ≤ this → POOR sync

# ─────────────────────────────────────────
#  Evidence fusion weights
# ─────────────────────────────────────────

WEIGHT_VISUAL   = 0.55
WEIGHT_AUDIO    = 0.30
WEIGHT_SYNC     = 0.15

# ─────────────────────────────────────────
#  Classification thresholds
# ─────────────────────────────────────────

CLASSIFICATION_FAKE_THRESHOLD    = 0.65   # weighted score ≥ this → LIKELY_FAKE
CLASSIFICATION_REAL_THRESHOLD    = 0.35   # weighted score ≤ this → LIKELY_REAL
# Between the two → UNCERTAIN

# ─────────────────────────────────────────
#  Output
# ─────────────────────────────────────────

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")