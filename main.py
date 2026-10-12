#!/usr/bin/env python3
"""
main.py — Realitics CLI entry point.

Usage:
    python main.py --video path/to/video.mp4
    python main.py --video path/to/video.mp4 --output results/result.json
    python main.py --video path/to/video.mp4 --device cpu
    python main.py --video path/to/video.mp4 --verbose
"""

import argparse
import logging
import os
import sys
import time


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(levelname)s  %(message)s",
        level=level,
    )


def _bar(char: str = "─", width: int = 60) -> str:
    return char * width


def _section(title: str) -> str:
    return f"\n{_bar()}\n{title}\n{_bar()}\n"


def _score_label(score: float) -> str:
    if score >= 0.75:
        return "HIGHLY SUSPICIOUS"
    if score >= 0.55:
        return "SUSPICIOUS"
    if score <= 0.30:
        return "CONSISTENT WITH REAL VIDEO"
    return "BORDERLINE"


def _print_report(result, elapsed: float) -> None:
    """Print the formatted terminal report."""

    SEP   = "=" * 60
    THIN  = "─" * 60

    meta  = result.video_metadata
    vt    = result.visual_temporal
    aud   = result.audio
    sync  = result.sync
    expl  = result.explanation

    print()
    print(SEP)
    print("                    REALITICS")
    print("            DEEPFAKE FORENSIC ANALYSIS")
    print(SEP)
    print()
    print(f"Video:  {result.video_path}")
    print()

    # ── Video info ─────────────────────────────────────────────────────
    print(THIN)
    print("VIDEO INFORMATION")
    print(THIN)
    dur  = meta.get("duration", 0.0)
    fps  = meta.get("fps", 0.0)
    w    = meta.get("width", 0)
    h    = meta.get("height", 0)
    nf   = meta.get("frames_sampled", 0)
    nd   = vt.get("faces_detected", 0)
    print(f"  Duration:              {dur:.2f} seconds")
    print(f"  FPS:                   {fps:.1f}")
    print(f"  Resolution:            {w} x {h}")
    print(f"  Frames sampled:        {nf}")
    print(f"  Faces detected:        {nd}")

    # ── Visual / temporal ──────────────────────────────────────────────
    print()
    print(THIN)
    print("VISUAL / TEMPORAL ANALYSIS")
    print(THIN)
    if vt.get("available"):
        print(f"  Feature dimension:     {vt.get('feature_dimension', 2048)}")
        print(f"  Sequence length:       {vt.get('sequence_length', 0)}")
        vs  = vt["fake_score"]
        print(f"  BiLSTM manipulation score:  {vs:.4f}")
        print(f"  Assessment:            {_score_label(vs)}")
    else:
        print(f"  Status:  UNAVAILABLE")
        if vt.get("error"):
            print(f"  Reason:  {vt['error']}")

    # ── Audio ──────────────────────────────────────────────────────────
    print()
    print(THIN)
    print("AUDIO ANALYSIS")
    print(THIN)
    if aud.get("available"):
        print(f"  Audio available:       YES")
        print(f"  Segments analyzed:     {aud.get('segments_analyzed', 0)}")
        print(f"  Suspicious segments:   {aud.get('segments_suspicious', 0)}")
        as_ = aud["fake_score"]
        print(f"  Audio manipulation score:   {as_:.4f}")
        print(f"  Assessment:            {_score_label(as_)}")
    else:
        print(f"  Audio available:       NO")
        if aud.get("error"):
            print(f"  Reason:  {aud['error']}")

    # ── Synchronisation ────────────────────────────────────────────────
    print()
    print(THIN)
    print("AUDIO-VISUAL SYNCHRONISATION")
    print(THIN)
    if sync.get("available"):
        print(f"  Score at zero offset:  {sync.get('score_at_zero', 0.0):.4f}")
        print(f"  Best offset:           {sync.get('best_offset', 0)} frames")
        print(f"  Confidence:            {sync.get('confidence', 0.0):.4f}")
        print(f"  Synchronisation:       {sync.get('sync_quality', 'N/A')}")
    else:
        print(f"  Status:  UNAVAILABLE")
        if sync.get("error"):
            print(f"  Reason:  {sync['error']}")

    # ── Final assessment ───────────────────────────────────────────────
    print()
    print(THIN)
    print("FINAL ASSESSMENT")
    print(THIN)
    score = result.final_score
    cls   = result.classification
    conf  = result.confidence

    print(f"  MANIPULATION SCORE:    {score:.4f}" if score is not None else "  MANIPULATION SCORE:    N/A")
    print()
    print(f"  CLASSIFICATION:        {cls}")
    print(f"  CONFIDENCE:            {conf}")

    # ── Explanation ────────────────────────────────────────────────────
    print()
    print(THIN)
    print("WHY?")
    print(THIN)
    print()
    summary = expl.get("summary", "")
    # Word-wrap at 60 chars
    _wrap_print(summary, width=60)
    print()
    for point in expl.get("points", []):
        _wrap_print("• " + point, width=58, indent="  ")
        print()

    # Ranked evidence
    ranked = expl.get("ranked_evidence", [])
    if ranked:
        print()
        print("  Evidence ranking:")
        for i, ev in enumerate(ranked, 1):
            sev_str = f"[{ev['severity']}]" if ev.get('severity') else ""
            print(f"    {i}. {ev['modality']}  {sev_str}")

    # ── Disclaimer ─────────────────────────────────────────────────────
    print()
    print(THIN)
    print("DISCLAIMER")
    print(THIN)
    _wrap_print(
        "This is a model-based forensic assessment and not definitive "
        "proof of manipulation. Results should be interpreted in context.",
        width=60,
    )
    print()
    print(f"  Analysis time: {elapsed:.1f} seconds")
    print()
    print(SEP)
    print()


def _wrap_print(text: str, width: int = 60, indent: str = "  ") -> None:
    """Simple word-wrap printer."""
    words = text.split()
    line  = indent
    for word in words:
        if len(line) + len(word) + 1 > width:
            print(line)
            line = indent + word + " "
        else:
            line += word + " "
    if line.strip():
        print(line)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="realitics",
        description="Realitics — Explainable Deepfake Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--video", "-v",
        required=True,
        metavar="PATH",
        help="Path to the video file to analyse.",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        metavar="PATH",
        help="Save the JSON result to this path (default: results/<video>_result.json).",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda"],
        help="Override the compute device (default: auto-detect).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _setup_logging(args.verbose)

    # Ensure the project root is on sys.path
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Determine output path
    video_stem = os.path.splitext(os.path.basename(args.video))[0]
    output_path = args.output or os.path.join(
        project_root, "results", f"{video_stem}_result.json"
    )

    # Load and run
    try:
        from inference.pipeline import RealiticsDetector
    except ImportError as e:
        print(f"\nERROR: Failed to import Realitics pipeline: {e}")
        print("Make sure all dependencies are installed (see requirements.txt).\n")
        return 1

    t0 = time.time()

    try:
        detector = RealiticsDetector(device=args.device)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}\n")
        print(
            "Place the trained checkpoints in the checkpoints/ directory:\n"
            "    checkpoints/best_bilstm.pt\n"
            "    checkpoints/realitics_audio_cnn_v1.pth\n"
            "    checkpoints/syncnet_best.pt\n"
        )
        return 1
    except Exception as e:
        print(f"\nERROR loading models: {e}\n")
        logging.exception("Model loading failed")
        return 1

    try:
        result = detector.analyze(args.video)
    except Exception as e:
        print(f"\nERROR during analysis: {e}\n")
        logging.exception("Analysis failed")
        return 1

    elapsed = time.time() - t0

    # Print terminal report
    _print_report(result, elapsed)

    # Save JSON
    try:
        from utils.serialization import save_json
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        save_json(result.to_dict(), output_path)
        print(f"  JSON result saved to: {output_path}")
        print()
    except Exception as e:
        print(f"  WARNING: Could not save JSON result: {e}")

    # Exit code: 0=real, 1=fake, 2=uncertain
    code_map = {"LIKELY_REAL": 0, "LIKELY_FAKE": 1, "UNCERTAIN": 2}
    return code_map.get(result.classification, 2)


if __name__ == "__main__":
    sys.exit(main())
