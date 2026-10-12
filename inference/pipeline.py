"""
inference/pipeline.py — RealiticsDetector: the main entry point.

Loads all models once and exposes:

    detector = RealiticsDetector()
    result   = detector.analyze(video_path)

Internally orchestrates:
    video → frames → MTCNN → Xception → BiLSTM   (visual-temporal)
    video → audio → Audio CNN                      (audio)
    video + audio → SyncNet                        (synchronisation)
    evidence → aggregation → explanation           (final result)
"""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  DetectionResult dataclass
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class DetectionResult:
    """Complete result of one Realitics analysis run."""

    video_path: str
    video_metadata: Dict                  = field(default_factory=dict)

    visual_temporal: Dict                 = field(default_factory=dict)
    audio: Dict                           = field(default_factory=dict)
    sync: Dict                            = field(default_factory=dict)

    evidence: List[Dict]                  = field(default_factory=list)

    final_score: Optional[float]          = None
    classification: str                   = "UNCERTAIN"
    confidence: str                       = "LOW"

    explanation: Dict                     = field(default_factory=dict)

    error: Optional[str]                  = None

    def to_dict(self) -> Dict:
        """Convert to a JSON-serialisable dict."""
        from utils.serialization import _to_serialisable
        return _to_serialisable(asdict(self))

    def to_json(self, indent: int = 2) -> str:
        """Convert to a JSON string."""
        import json
        from utils.serialization import _to_serialisable
        return json.dumps(_to_serialisable(asdict(self)), indent=indent)


# ─────────────────────────────────────────────────────────────────────────────
#  RealiticsDetector
# ─────────────────────────────────────────────────────────────────────────────


class RealiticsDetector:
    """
    Loads all models once and provides an analyze() method.

    Usage:
        detector = RealiticsDetector()
        result   = detector.analyze("path/to/video.mp4")
    """

    def __init__(self, device: Optional[str] = None):
        import config
        from utils.checkpoint import validate_checkpoints, load_bilstm, load_audio_cnn, load_syncnet

        self.device = device or config.DEVICE
        logger.info("Device: %s", self.device.upper())
        print(f"\nDevice: {self.device.upper()}")

        # Validate all checkpoints before loading anything
        project_root = os.path.dirname(os.path.dirname(__file__))
        validate_checkpoints(project_root)

        # Load models (once)
        logger.info("Loading BiLSTM...")
        self.bilstm = load_bilstm(config.BILSTM_CHECKPOINT, self.device)

        logger.info("Loading AudioCNN...")
        self.audio_cnn = load_audio_cnn(config.AUDIO_CHECKPOINT, self.device)

        logger.info("Loading SyncNet...")
        self.syncnet = load_syncnet(config.SYNCNET_CHECKPOINT, self.device)

        logger.info("Loading Xception41 (downloads weights if not cached)...")
        from models.xception import XceptionFeatureExtractor
        self.xception = XceptionFeatureExtractor(
            model_name=config.XCEPTION_MODEL,
            pretrained=config.XCEPTION_PRETRAINED,
        ).to(self.device)
        self.xception.eval()

        # Build MTCNN
        logger.info("Building MTCNN face detector...")
        from preprocessing.face import build_mtcnn
        self.mtcnn = build_mtcnn(self.device)

        logger.info("All models loaded successfully.")

    # ------------------------------------------------------------------

    def analyze(self, video_path: str) -> DetectionResult:
        """
        Run the complete Realitics pipeline on a video.

        Args:
            video_path : path to the video file

        Returns:
            DetectionResult
        """
        import config
        from preprocessing.video import get_video_metadata, extract_frames
        from preprocessing.face import detect_faces
        from preprocessing.audio import extract_audio_from_video
        from inference.visual_temporal import run_visual_temporal_pipeline
        from inference.audio import run_audio_pipeline
        from inference.sync import run_sync_pipeline
        from explanation.evidence import compile_evidence
        from explanation.engine import (
            aggregate_score, classify, confidence_label, generate_explanation,
        )

        result = DetectionResult(video_path=video_path)

        # ── 0. Validate input ───────────────────────────────────────────────
        if not os.path.isfile(video_path):
            result.error = f"Video file not found: {video_path}"
            logger.error(result.error)
            return result

        # ── 1. Video metadata ───────────────────────────────────────────────
        logger.info("[1/7] Reading video metadata...")
        try:
            result.video_metadata = get_video_metadata(video_path)
        except Exception as e:
            result.error = f"Cannot read video: {e}"
            return result

        # ── 2. Frame extraction ─────────────────────────────────────────────
        logger.info("[2/7] Sampling frames...")
        try:
            frames, timestamps = extract_frames(
                video_path,
                frame_interval=config.FRAME_INTERVAL,
                max_frames=config.MAX_FRAMES,
            )
        except Exception as e:
            result.error = f"Frame extraction failed: {e}"
            return result

        result.video_metadata["frames_sampled"] = len(frames)

        # ── 3. Face detection ───────────────────────────────────────────────
        logger.info("[3/7] Detecting faces (MTCNN)...")
        try:
            face_tensors, failed_idxs = detect_faces(frames, self.mtcnn)
        except Exception as e:
            face_tensors = [None] * len(frames)
            failed_idxs  = list(range(len(frames)))
            logger.warning("Face detection failed: %s", e)

        # ── 4. Visual-temporal pipeline ─────────────────────────────────────
        logger.info("[4/7] Running Xception → BiLSTM...")
        try:
            vt_result = run_visual_temporal_pipeline(
                frames, face_tensors, failed_idxs, timestamps,
                self.xception, self.bilstm, self.device,
                max_frames=config.MAX_FRAMES,
            )
        except Exception as e:
            logger.error("Visual-temporal pipeline error: %s", e)
            vt_result = {
                "available": False, "fake_score": None, "frames_sampled": len(frames),
                "faces_detected": 0, "faces_failed": len(frames),
                "feature_dimension": 2048, "sequence_length": 0,
                "timestamps": timestamps, "severity": "unavailable",
                "error": str(e),
            }
        result.visual_temporal = vt_result

        # ── 5. Audio pipeline ────────────────────────────────────────────────
        logger.info("[5/7] Extracting audio and running Audio CNN...")
        try:
            waveform = extract_audio_from_video(video_path, config.AUDIO_SAMPLE_RATE)
        except Exception as e:
            logger.warning("Audio extraction error: %s", e)
            waveform = None

        try:
            aud_result = run_audio_pipeline(
                waveform, self.audio_cnn, self.device,
                sample_rate=config.AUDIO_SAMPLE_RATE,
                chunk_duration=config.AUDIO_CHUNK_DURATION,
                n_fft=config.AUDIO_N_FFT,
                hop_length=config.AUDIO_HOP_LENGTH,
                n_mels=config.AUDIO_N_MELS,
                f_min=config.AUDIO_F_MIN,
                f_max=config.AUDIO_F_MAX,
            )
        except Exception as e:
            logger.error("Audio pipeline error: %s", e)
            aud_result = {
                "available": False, "fake_score": None, "segments_analyzed": 0,
                "segments_suspicious": 0, "segments": [], "severity": "unavailable",
                "error": str(e),
            }
        result.audio = aud_result

        # ── 6. SyncNet pipeline ──────────────────────────────────────────────
        logger.info("[6/7] Running SyncNet synchronisation analysis...")
        try:
            sync_result = run_sync_pipeline(
                video_path, self.syncnet, self.device,
                offset_min=config.SYNC_OFFSET_MIN,
                offset_max=config.SYNC_OFFSET_MAX,
                win=config.SYNC_WIN,
                mel_steps=config.SYNC_MEL_STEPS,
                mel_sr=float(config.SYNC_MEL_SR),
                face_size=config.SYNC_FACE_SIZE,
                good_confidence=config.SYNC_GOOD_CONFIDENCE,
                bad_confidence=config.SYNC_BAD_CONFIDENCE,
            )
        except Exception as e:
            logger.error("SyncNet pipeline error: %s", e)
            sync_result = {
                "available": False, "score_at_zero": None, "best_score": None,
                "best_offset": None, "median_offset_score": None, "confidence": None,
                "offset_curve": {}, "sync_quality": "UNAVAILABLE",
                "severity": "unavailable", "error": str(e),
            }
        result.sync = sync_result

        # ── 7. Evidence aggregation & explanation ────────────────────────────
        logger.info("[7/7] Aggregating evidence and generating explanation...")
        evidence = compile_evidence(vt_result, aud_result, sync_result)

        final_score, fusion_note = aggregate_score(
            vt_result, aud_result, sync_result,
            w_visual=config.WEIGHT_VISUAL,
            w_audio=config.WEIGHT_AUDIO,
            w_sync=config.WEIGHT_SYNC,
        )

        classification = classify(
            final_score,
            fake_thresh=config.CLASSIFICATION_FAKE_THRESHOLD,
            real_thresh=config.CLASSIFICATION_REAL_THRESHOLD,
        )

        conf_label = confidence_label(final_score, classification)

        explanation = generate_explanation(evidence, final_score, classification)

        result.evidence       = [
            {"type": item.type, "severity": item.severity, "description": item.description}
            for item in evidence.items
        ]
        result.final_score    = final_score
        result.classification = classification
        result.confidence     = conf_label
        result.explanation    = explanation

        logger.info(
            "Analysis complete: %s (score=%.4f, confidence=%s)",
            classification, final_score, conf_label,
        )
        return result
