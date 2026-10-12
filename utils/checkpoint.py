"""
utils/checkpoint.py — Checkpoint loading utilities.

Validates that required checkpoint files exist and loads them safely.
"""

import logging
import os
from typing import Dict

import torch

logger = logging.getLogger(__name__)

REQUIRED_CHECKPOINTS = {
    "bilstm":   "checkpoints/best_bilstm.pt",
    "audio_cnn": "checkpoints/realitics_audio_cnn_v1.pth",
    "syncnet":  "checkpoints/syncnet_best.pt",
}


def validate_checkpoints(base_dir: str = ".") -> None:
    """
    Verify that all required checkpoint files exist.

    Raises:
        FileNotFoundError: listing every missing checkpoint.
    """
    missing = []
    for name, rel_path in REQUIRED_CHECKPOINTS.items():
        full = os.path.join(base_dir, rel_path)
        if not os.path.isfile(full):
            missing.append(full)

    if missing:
        msg = "Missing checkpoints:\n" + "\n".join(f"  {p}" for p in missing)
        raise FileNotFoundError(msg)

    logger.info("All required checkpoints found.")


def load_state_dict(path: str, device: str = "cpu") -> Dict:
    """Load a state-dict from a .pt / .pth file."""
    logger.info("Loading checkpoint: %s", path)
    state = torch.load(path, map_location=device, weights_only=True)
    return state


def load_bilstm(path: str, device: str = "cpu"):
    """Load the DeepfakeBiLSTM model from the given checkpoint path."""
    from models.bilstm import DeepfakeBiLSTM
    import config

    model = DeepfakeBiLSTM(
        input_size=config.BILSTM_INPUT_SIZE,
        hidden_size=config.BILSTM_HIDDEN_SIZE,
        num_layers=config.BILSTM_NUM_LAYERS,
        dropout=config.BILSTM_DROPOUT,
    )
    state = load_state_dict(path, device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    logger.info("BiLSTM loaded on %s", device)
    return model


def load_audio_cnn(path: str, device: str = "cpu"):
    """Load the AudioCNN model from the given checkpoint path."""
    from models.audio_cnn import AudioCNN

    model = AudioCNN()
    ck = load_state_dict(path, device)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info("AudioCNN loaded on %s", device)
    return model


def load_syncnet(path: str, device: str = "cpu"):
    """Load the SyncNet model from the given checkpoint path."""
    from models.syncnet import SyncNet
    import config

    model = SyncNet(emb=config.SYNC_EMB, win=config.SYNC_WIN, face_size=config.SYNC_FACE_SIZE)
    state = load_state_dict(path, device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    logger.info("SyncNet loaded on %s", device)
    return model
