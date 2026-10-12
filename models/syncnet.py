"""
models/syncnet.py — Wav2Lip-style SyncNet.

Reconstructed exactly from the SyncNet training notebook.

Architecture:
    face branch : processes WIN*3 channel uint8 mouth-region frames
    audio branch: processes (1, 80, 16) mel-spectrogram window
    Both branches produce EMB-dimensional L2-normalised embeddings.
    Similarity = cosine(face_emb, audio_emb).
    Output is NOT a direct fake probability; it is a synchronisation
    similarity score.

Checkpoint key names confirmed against syncnet_best.pt:
    scale, bias
    face.0.b.0.weight, face.0.b.1.weight, …
    audio.0.b.0.weight, …
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Cv(nn.Module):
    """Conv2D → BN → (optional residual) → ReLU block."""

    def __init__(self, ci: int, co: int, k: int, st, p: int, res: bool = False):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(ci, co, k, st, p),
            nn.BatchNorm2d(co),
        )
        self.res = res
        self.act = nn.ReLU(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o = self.b(x)
        return self.act(o + x if self.res else o)


class SyncNet(nn.Module):
    """
    Audio-visual synchronisation network.

    Inputs:
        v : [B, WIN*3, FACE//2, FACE]  – mouth region frames (uint8 or float)
        a : [B, 1, 80, 16]             – mel-spectrogram window

    Outputs:
        (scaled_cos, cos)  — cosine similarity between embeddings
        Higher cosine → better audio-visual synchronisation.
    """

    def __init__(self, emb: int = 512, win: int = 5, face_size: int = 96):
        super().__init__()

        # Attribute names MUST match checkpoint key prefixes ("face.*", "audio.*")
        self.face = nn.Sequential(
            _Cv(win * 3, 32, 7, 1, 3),
            _Cv(32, 64, 5, (1, 2), 2),
            _Cv(64, 64, 3, 1, 1, res=True),
            _Cv(64, 64, 3, 1, 1, res=True),
            _Cv(64, 128, 3, 2, 1),
            _Cv(128, 128, 3, 1, 1, res=True),
            _Cv(128, 128, 3, 1, 1, res=True),
            _Cv(128, 256, 3, 2, 1),
            _Cv(256, 256, 3, 1, 1, res=True),
            _Cv(256, 256, 3, 1, 1, res=True),
            _Cv(256, 512, 3, 2, 1),
            _Cv(512, 512, 3, 1, 1, res=True),
            _Cv(512, 512, 3, 1, 1, res=True),
            _Cv(512, 512, 3, 1, 0),
            _Cv(512, 512, 1, 1, 0),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, emb),
        )

        self.audio = nn.Sequential(
            _Cv(1, 32, 3, 1, 1),
            _Cv(32, 32, 3, 1, 1, res=True),
            _Cv(32, 32, 3, 1, 1, res=True),
            _Cv(32, 64, 3, (3, 1), 1),
            _Cv(64, 64, 3, 1, 1, res=True),
            _Cv(64, 64, 3, 1, 1, res=True),
            _Cv(64, 128, 3, 3, 1),
            _Cv(128, 128, 3, 1, 1, res=True),
            _Cv(128, 128, 3, 1, 1, res=True),
            _Cv(128, 256, 3, (3, 2), 1),
            _Cv(256, 256, 3, 1, 1, res=True),
            _Cv(256, 256, 3, 1, 1, res=True),
            _Cv(256, 512, 3, 1, 0),
            _Cv(512, 512, 1, 1, 0),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, emb),
        )

        self.scale = nn.Parameter(torch.tensor(10.0))
        self.bias  = nn.Parameter(torch.tensor(0.0))

    def enc_v(self, v: torch.Tensor) -> torch.Tensor:
        """Encode mouth-region frames.  v: uint8 or float [B, WIN*3, 48, 96]."""
        return F.normalize(self.face(v.float() / 127.5 - 1), dim=-1)

    def enc_a(self, a: torch.Tensor) -> torch.Tensor:
        """Encode mel-spectrogram window.  a: float [B, 1, 80, 16]."""
        return F.normalize(self.audio(a), dim=-1)

    def forward(self, v: torch.Tensor, a: torch.Tensor):
        cos = (self.enc_v(v) * self.enc_a(a)).sum(-1)
        return self.scale * cos + self.bias, cos
