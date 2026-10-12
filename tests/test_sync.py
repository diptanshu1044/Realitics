"""
tests/test_sync.py — Unit tests for SyncNet preprocessing.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np


class TestSyncPreprocessing(unittest.TestCase):
    def test_melspec_shape(self):
        try:
            import librosa
            from scipy import signal
        except ImportError:
            self.skipTest("librosa / scipy not installed")

        from preprocessing.lipsync import _syncnet_melspec
        waveform = np.random.randn(16000 * 5).astype(np.float32)
        mel = _syncnet_melspec(waveform)
        # Should be (steps, 80)
        self.assertEqual(mel.shape[1], 80)
        self.assertGreater(mel.shape[0], 0)

    def test_melspec_range(self):
        try:
            import librosa
            from scipy import signal
        except ImportError:
            self.skipTest("librosa / scipy not installed")

        from preprocessing.lipsync import _syncnet_melspec
        waveform = np.random.randn(16000 * 2).astype(np.float32)
        mel = _syncnet_melspec(waveform)
        # Should be clipped to [-4, 4]
        self.assertLessEqual(float(mel.max()), 4.01)
        self.assertGreaterEqual(float(mel.min()), -4.01)

    def test_build_sync_windows(self):
        from preprocessing.lipsync import build_sync_windows
        # 50 mouth frames, 200 mel steps
        mouth_frames = [np.zeros((48, 96, 3), dtype=np.uint8) for _ in range(50)]
        mel = np.zeros((200, 80), dtype=np.float32)
        fps = 25.0
        windows = build_sync_windows(mouth_frames, mel, fps, win=5, mel_steps=16, mel_sr=80.0)
        self.assertGreater(len(windows), 0)
        v, a, idx = windows[0]
        self.assertEqual(v.shape[0], 15)   # WIN*3
        self.assertEqual(a.shape, (1, 80, 16))


if __name__ == "__main__":
    unittest.main()
