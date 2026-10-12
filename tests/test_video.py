"""
tests/test_video.py — Unit tests for video frame extraction.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class TestVideoExtraction(unittest.TestCase):
    def test_invalid_path_raises(self):
        from preprocessing.video import extract_frames
        with self.assertRaises(FileNotFoundError):
            extract_frames("/nonexistent/video.mp4")

    def test_get_metadata_invalid(self):
        from preprocessing.video import get_video_metadata
        with self.assertRaises(FileNotFoundError):
            get_video_metadata("/nonexistent/video.mp4")


if __name__ == "__main__":
    unittest.main()
