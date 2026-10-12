"""
models/audio_cnn.py — Audio deepfake classifier.

Reconstructed from the training notebook and confirmed against the
checkpoint metadata stored in realitics_audio_cnn_v1.pth.

Architecture:
    Conv2d(1→16, k=3, p=1) → ReLU → MaxPool2d(2)
    Conv2d(16→32, k=3, p=1) → ReLU → MaxPool2d(2)
    Conv2d(32→64, k=3, p=1) → ReLU → MaxPool2d(2)
    AdaptiveAvgPool2d(1,1)
    Flatten → Dropout(0.3) → Linear(64→2)

Label mapping: 0=REAL, 1=FAKE
"""

import torch
import torch.nn as nn


class AudioCNN(nn.Module):
    """Lightweight CNN that classifies 3-second mel-spectrogram chunks."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : [batch, 1, n_mels, time_steps]  – normalised mel-spectrogram

        Returns:
            logits : [batch, 2]
        """
        x = self.features(x)
        return self.classifier(x)
