"""
tests/test_aggregation.py — Unit tests for evidence aggregation and explanation.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class TestAggregation(unittest.TestCase):

    def _make_vt(self, score):
        return {
            "available": True, "fake_score": score, "severity": "high",
            "frames_sampled": 30, "faces_detected": 28, "faces_failed": 2,
            "feature_dimension": 2048, "sequence_length": 28, "timestamps": [],
            "error": None,
        }

    def _make_aud(self, score):
        return {
            "available": True, "fake_score": score, "fake_score_median": score,
            "segments_analyzed": 5, "segments_suspicious": 3, "severity": "medium",
            "highest_scoring_segment": None, "segments": [], "error": None,
        }

    def _make_sync(self, confidence):
        sev = "low" if confidence >= 0.10 else ("high" if confidence <= -0.05 else "medium")
        qual = "GOOD" if confidence >= 0.10 else ("POOR" if confidence <= -0.05 else "MODERATE")
        return {
            "available": True, "score_at_zero": 0.3, "best_score": 0.4,
            "best_offset": 2, "median_offset_score": 0.25, "confidence": confidence,
            "offset_curve": {}, "sync_quality": qual, "severity": sev, "error": None,
        }

    def test_classify_fake(self):
        from explanation.engine import classify
        self.assertEqual(classify(0.80), "LIKELY_FAKE")

    def test_classify_real(self):
        from explanation.engine import classify
        self.assertEqual(classify(0.20), "LIKELY_REAL")

    def test_classify_uncertain(self):
        from explanation.engine import classify
        self.assertEqual(classify(0.50), "UNCERTAIN")

    def test_aggregate_all_available(self):
        from explanation.engine import aggregate_score
        vt   = self._make_vt(0.90)
        aud  = self._make_aud(0.75)
        sync = self._make_sync(-0.10)
        score, note = aggregate_score(vt, aud, sync)
        self.assertGreater(score, 0.5)
        self.assertIn("visual", note)

    def test_aggregate_audio_unavailable(self):
        from explanation.engine import aggregate_score
        vt   = self._make_vt(0.90)
        aud  = {"available": False, "fake_score": None, "error": "no audio"}
        sync = self._make_sync(0.15)
        score, note = aggregate_score(vt, aud, sync)
        # Score should still be computable from the remaining modalities
        self.assertIsNotNone(score)
        self.assertIn("renormalised", note)

    def test_generate_explanation_fake(self):
        from explanation.evidence import compile_evidence
        from explanation.engine import generate_explanation
        vt   = self._make_vt(0.91)
        aud  = self._make_aud(0.76)
        sync = self._make_sync(-0.14)
        evidence = compile_evidence(vt, aud, sync)
        expl = generate_explanation(evidence, 0.88, "LIKELY_FAKE")
        self.assertIn("summary", expl)
        self.assertIn("points", expl)
        self.assertGreater(len(expl["points"]), 0)
        # Explanation must not hallucinate specific artefacts
        text = " ".join(expl["points"])
        for bad in ["jaw", "eyes", "skin", "GAN", "harmonics", "distort"]:
            self.assertNotIn(bad, text.lower())


class TestCheckpointValidation(unittest.TestCase):
    def test_missing_checkpoint_raises(self):
        from utils.checkpoint import validate_checkpoints
        with self.assertRaises(FileNotFoundError):
            validate_checkpoints("/nonexistent_dir")


if __name__ == "__main__":
    unittest.main()
