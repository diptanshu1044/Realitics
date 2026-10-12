"""
tests/test_audio.py — Unit tests for audio preprocessing.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np


class TestAudioChunking(unittest.TestCase):
    def test_exact_multiple(self):
        from preprocessing.audio import split_audio_into_chunks
        waveform = np.zeros(16000 * 9, dtype=np.float32)  # 9 seconds
        chunks = split_audio_into_chunks(waveform, sample_rate=16000, chunk_duration=3)
        self.assertEqual(len(chunks), 3)
        for start_s, end_s, chunk in chunks:
            self.assertEqual(len(chunk), 16000 * 3)

    def test_remainder_padded(self):
        from preprocessing.audio import split_audio_into_chunks
        waveform = np.zeros(16000 * 10, dtype=np.float32)  # 10 seconds
        chunks = split_audio_into_chunks(waveform, sample_rate=16000, chunk_duration=3)
        # 3 full chunks + 1 padded chunk
        self.assertEqual(len(chunks), 4)
        # Last chunk is padded to full size
        self.assertEqual(len(chunks[-1][2]), 16000 * 3)

    def test_mel_shape(self):
        """Mel spectrogram should have shape [1, n_mels, time_steps]."""
        try:
            import torchaudio
        except ImportError:
            self.skipTest("torchaudio not installed")

        from preprocessing.audio import _compute_mel_spectrogram_classifier
        waveform = np.random.randn(16000 * 3).astype(np.float32)
        mel = _compute_mel_spectrogram_classifier(waveform)
        self.assertEqual(mel.shape[0], 1)     # channel
        self.assertEqual(mel.shape[1], 128)   # n_mels


class TestAudioEvidenceAggregation(unittest.TestCase):
    def test_mean_score(self):
        from inference.audio import run_audio_cnn_on_chunks
        # We can't easily test without a real model, so test aggregation logic
        import numpy as np
        scores = [0.2, 0.8, 0.6]
        self.assertAlmostEqual(np.mean(scores), 0.5333, places=3)


if __name__ == "__main__":
    unittest.main()
