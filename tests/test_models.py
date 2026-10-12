"""
tests/test_models.py — Unit tests for model architecture and checkpoint loading.
"""

import os
import sys
import unittest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import numpy as np


class TestBiLSTMArchitecture(unittest.TestCase):
    def setUp(self):
        from models.bilstm import DeepfakeBiLSTM
        self.model = DeepfakeBiLSTM()
        self.model.eval()

    def test_output_shape_single(self):
        x = torch.zeros(1, 30, 2048)
        lengths = torch.tensor([30])
        with torch.no_grad():
            out = self.model(x, lengths)
        self.assertEqual(out.shape, (1,))

    def test_output_shape_batch(self):
        x = torch.zeros(4, 30, 2048)
        lengths = torch.tensor([30, 20, 10, 5])
        with torch.no_grad():
            out = self.model(x, lengths)
        self.assertEqual(out.shape, (4,))

    def test_sigmoid_range(self):
        x = torch.randn(2, 30, 2048)
        lengths = torch.tensor([30, 30])
        with torch.no_grad():
            logits = self.model(x, lengths)
            probs  = torch.sigmoid(logits)
        self.assertTrue(torch.all(probs >= 0) and torch.all(probs <= 1))

    def test_checkpoint_loads(self):
        """Verify that the real checkpoint loads without key mismatches."""
        ck_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "checkpoints", "best_bilstm.pt",
        )
        if not os.path.isfile(ck_path):
            self.skipTest("Checkpoint not available")
        state = torch.load(ck_path, map_location="cpu", weights_only=True)
        missing, unexpected = self.model.load_state_dict(state, strict=True)
        # load_state_dict returns (missing_keys, unexpected_keys) only in newer torch
        # For strict=True, it raises on any mismatch — so reaching here means success


class TestAudioCNNArchitecture(unittest.TestCase):
    def setUp(self):
        from models.audio_cnn import AudioCNN
        self.model = AudioCNN()
        self.model.eval()

    def test_output_shape(self):
        x = torch.zeros(4, 1, 128, 188)   # typical 3-sec mel at hop=256
        with torch.no_grad():
            out = self.model(x)
        self.assertEqual(out.shape, (4, 2))

    def test_checkpoint_loads(self):
        ck_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "checkpoints", "realitics_audio_cnn_v1.pth",
        )
        if not os.path.isfile(ck_path):
            self.skipTest("Checkpoint not available")
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ck["model_state_dict"], strict=True)


class TestSyncNetArchitecture(unittest.TestCase):
    def setUp(self):
        from models.syncnet import SyncNet
        self.model = SyncNet(emb=512, win=5, face_size=96)
        self.model.eval()

    def test_output_shapes(self):
        v = torch.zeros(2, 15, 48, 96, dtype=torch.float32)  # [B, WIN*3, H, W]
        a = torch.zeros(2, 1, 80, 16)
        with torch.no_grad():
            scaled, cos = self.model(v, a)
        self.assertEqual(scaled.shape, (2,))
        self.assertEqual(cos.shape, (2,))

    def test_checkpoint_loads(self):
        ck_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "checkpoints", "syncnet_best.pt",
        )
        if not os.path.isfile(ck_path):
            self.skipTest("Checkpoint not available")
        state = torch.load(ck_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)


class TestFeatureSequence(unittest.TestCase):
    def test_padding(self):
        from inference.visual_temporal import build_feature_sequence
        features = np.random.randn(10, 2048).astype(np.float32)
        seq, length = build_feature_sequence(features, max_frames=30)
        self.assertEqual(seq.shape, (1, 30, 2048))
        self.assertEqual(length.item(), 10)
        # padded region should be zeros
        self.assertTrue(torch.all(seq[0, 10:] == 0))

    def test_truncation(self):
        from inference.visual_temporal import build_feature_sequence
        features = np.random.randn(50, 2048).astype(np.float32)
        seq, length = build_feature_sequence(features, max_frames=30)
        self.assertEqual(seq.shape, (1, 30, 2048))
        self.assertEqual(length.item(), 30)


if __name__ == "__main__":
    unittest.main()
