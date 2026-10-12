"""
tests/test_pipeline.py — Integration / end-to-end pipeline smoke tests.

These tests use mock models to verify the pipeline wiring without requiring
real video files or GPU.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch


class MockBiLSTM:
    """Returns a constant logit of 2.2 (sigmoid ≈ 0.9)."""
    def __call__(self, x, lengths):
        return torch.tensor([2.2] * x.shape[0])

    def eval(self):
        return self

    def to(self, device):
        return self


class MockAudioCNN:
    """Returns logits slightly favouring FAKE."""
    def __call__(self, x):
        batch = x.shape[0]
        return torch.tensor([[1.0, 2.0]] * batch)

    def eval(self):
        return self

    def to(self, device):
        return self


class MockSyncNet:
    """Returns a slightly positive cosine."""
    def __call__(self, v, a):
        b = v.shape[0]
        cos = torch.full((b,), 0.3)
        return 10.0 * cos, cos

    def eval(self):
        return self

    def to(self, device):
        return self


class TestEvidenceCompilation(unittest.TestCase):
    """Tests the evidence compilation logic with synthetic data."""

    def _vt(self, score, available=True):
        return {
            "available": available, "fake_score": score if available else None,
            "frames_sampled": 30, "faces_detected": 28, "faces_failed": 2,
            "feature_dimension": 2048, "sequence_length": 28,
            "timestamps": [], "severity": "high" if score > 0.7 else "low",
            "error": None,
        }

    def _aud(self, score, available=True):
        return {
            "available": available, "fake_score": score if available else None,
            "fake_score_median": score, "segments_analyzed": 5,
            "segments_suspicious": 3, "segments": [],
            "highest_scoring_segment": None,
            "severity": "medium", "error": None,
        }

    def _sync(self, conf, available=True):
        qual = "GOOD" if conf >= 0.1 else "POOR"
        sev  = "low" if conf >= 0.1 else "high"
        return {
            "available": available, "score_at_zero": 0.3, "best_score": 0.4,
            "best_offset": 0, "median_offset_score": 0.25, "confidence": conf,
            "offset_curve": {}, "sync_quality": qual, "severity": sev, "error": None,
        }

    def test_all_available_high_fake(self):
        from explanation.evidence import compile_evidence
        from explanation.engine import aggregate_score, classify

        vt   = self._vt(0.91)
        aud  = self._aud(0.76)
        sync = self._sync(-0.14)
        evidence = compile_evidence(vt, aud, sync)
        score, _ = aggregate_score(vt, aud, sync)
        cls = classify(score)
        self.assertEqual(cls, "LIKELY_FAKE")
        self.assertEqual(len(evidence.items), 3)

    def test_audio_unavailable(self):
        from explanation.evidence import compile_evidence
        from explanation.engine import aggregate_score, classify

        vt   = self._vt(0.91)
        aud  = self._aud(None, available=False)
        sync = self._sync(0.15)
        evidence = compile_evidence(vt, aud, sync)
        score, note = aggregate_score(vt, aud, sync)
        # Score should still be computable
        self.assertIsNotNone(score)

    def test_low_scores_real(self):
        from explanation.evidence import compile_evidence
        from explanation.engine import aggregate_score, classify

        vt   = self._vt(0.15)
        aud  = self._aud(0.18)
        sync = self._sync(0.20)
        score, _ = aggregate_score(vt, aud, sync)
        cls = classify(score)
        self.assertEqual(cls, "LIKELY_REAL")


if __name__ == "__main__":
    unittest.main()
