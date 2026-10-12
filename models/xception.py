"""
models/xception.py — Xception41 2048-D feature extractor.

Reconstructed from the training notebook:
    timm.create_model("xception41", pretrained=True, num_classes=0)

MTCNN with post_process=True already normalises face crops to [-1, 1],
which matches what the training notebook used (it relied on the same
MTCNN+Xception41 stack without any additional normalisation step).

Do NOT replace this with another model.
Do NOT treat the output as a fake score — it is a 2048-D feature vector.
"""

import torch
import torch.nn as nn


class XceptionFeatureExtractor(nn.Module):
    """Thin wrapper around timm's xception41 that outputs 2048-D features."""

    def __init__(self, model_name: str = "xception41", pretrained: bool = True):
        super().__init__()
        try:
            import timm
        except ImportError:
            raise ImportError(
                "timm is required for Xception feature extraction. "
                "Install it with: pip install timm"
            )
        self.model = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0
        )
        # Verify output dimension
        assert self.model.num_features == 2048, (
            f"Expected 2048-D features, got {self.model.num_features}. "
            "Ensure you are using xception41."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : [batch, 3, 299, 299]  – face crops in [-1, 1] from MTCNN

        Returns:
            features : [batch, 2048]
        """
        return self.model(x)
