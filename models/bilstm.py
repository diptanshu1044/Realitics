"""
models/bilstm.py — Temporal deepfake classifier.

Reconstructed exactly from the training notebook.

Architecture:
    BiLSTM  (input 2048 → hidden 256, 2 layers, bidirectional)
    Dropout (0.3)
    Linear  (512 → 1)

Usage:
    model = DeepfakeBiLSTM()
    logit = model(features, lengths)          # [B]
    score = torch.sigmoid(logit).item()       # fake probability
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class DeepfakeBiLSTM(nn.Module):
    """BiLSTM over per-frame Xception features → one real/fake logit per video."""

    def __init__(
        self,
        input_size: int = 2048,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x       : [batch, time, 2048]  – padded feature sequence
            lengths : [batch]              – true (unpadded) sequence lengths

        Returns:
            logit   : [batch]
        """
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)

        # Forward + backward final hidden states of the last layer
        rep = torch.cat([hidden[-2], hidden[-1]], dim=1)   # [batch, hidden*2]
        return self.classifier(self.dropout(rep)).squeeze(1)  # [batch]
