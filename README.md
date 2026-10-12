# Realitics — Explainable Deepfake Detection

A local, fully offline deepfake detection pipeline for video analysis.

## What is Realitics?

Realitics is a final-year project that combines three independently trained models
to determine whether a video is real or manipulated, and explains why it reached
that conclusion.

---

## Architecture

```
INPUT VIDEO
     │
     ├────── VIDEO PIPELINE ──────────────────────────────────┐
     │            │                                            │
     │      Frame sampling                                     │
     │            │                                            │
     │          MTCNN                                          │
     │            │                                            │
     │      Face detection                                     │
     │            │                                            │
     │       Xception41 ── Feature extractor (2048-D)         │
     │            │                                            │
     │          BiLSTM ── Temporal classifier                  │
     │            │                                            │
     │   Visual-temporal fake score                            │
     │                                                         │
     ├────── AUDIO PIPELINE ──────────────────────────────────┤
     │            │                                            │
     │      Audio extraction (FFmpeg, 16 kHz)                 │
     │            │                                            │
     │      3-second chunks → Mel-spectrogram                 │
     │            │                                            │
     │         Audio CNN ── Audio classifier                   │
     │            │                                            │
     │   Audio fake score                                      │
     │                                                         │
     └────── SYNCNET PIPELINE ────────────────────────────────┘
                  │
          Mouth-region frames
          Wav2Lip mel-spectrogram
                  │
               SyncNet ── Audio-visual synchronisation
                  │
          Synchronisation evidence

                  │
         Evidence Aggregation
                  │
         REAL / FAKE / UNCERTAIN
                  │
              Explanation
```

---

## Models

| Model | Role | Input | Output |
|---|---|---|---|
| **Xception41** | Feature extractor | 299×299 face crop | 2048-D feature |
| **BiLSTM** | Temporal classifier | Sequence of 2048-D features | Fake probability |
| **Audio CNN** | Audio classifier | 128-mel, 3-sec chunk | Fake probability |
| **SyncNet** | Sync analyser | 5 mouth frames + 80-mel window | Cosine similarity |

### Why Xception41?

Xception41 is used as a **feature extractor**, not a direct classifier.
It extracts a 2048-dimensional visual representation from each face crop.
These vectors are then fed as a temporal sequence to the BiLSTM.

### Why BiLSTM?

The BiLSTM models how facial features evolve over time (i.e., across frames).
A real face has natural temporal continuity; deepfakes often exhibit subtle
inconsistencies across frames. The BiLSTM is the trained temporal classifier
and is the primary source of visual-temporal fake evidence.

### Why Audio CNN?

The Audio CNN detects manipulation in the audio stream by classifying
mel-spectrogram chunks. It was trained to distinguish real from synthetic
speech audio.

### Why SyncNet?

SyncNet measures the synchronisation between mouth movement and speech.
Deepfakes created by face-swapping or voice-synthesis often break the
natural audio-visual alignment. SyncNet does **not** directly classify a
video as fake — it provides supporting synchronisation evidence.

---

## Installation

### System requirements

- Python 3.10+
- FFmpeg (required for audio extraction)

Install FFmpeg:
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

### Python dependencies

```bash
pip install -r requirements.txt
```

---

## Checkpoint placement

Place the three trained checkpoints in the `checkpoints/` directory:

```
checkpoints/
    best_bilstm.pt
    realitics_audio_cnn_v1.pth
    syncnet_best.pt
```

The program will refuse to run if any checkpoint is missing.

---

## Running inference

```bash
python main.py --video path/to/video.mp4
```

With optional arguments:

```bash
python main.py \
    --video path/to/video.mp4 \
    --output results/my_result.json \
    --device cpu \
    --verbose
```

---

## Output

### Terminal

A formatted report is printed to stdout including:
- Video metadata (duration, resolution, FPS)
- Visual-temporal analysis result
- Audio analysis result
- Synchronisation analysis result
- Final classification (LIKELY_FAKE / LIKELY_REAL / UNCERTAIN)
- Manipulation score
- Evidence-grounded explanation of the decision

### JSON

A structured JSON file is saved to `results/<video_name>_result.json`.

---

## Interpreting results

| Classification | Meaning |
|---|---|
| `LIKELY_FAKE` | Weighted manipulation score ≥ 0.65 |
| `LIKELY_REAL` | Weighted manipulation score ≤ 0.35 |
| `UNCERTAIN` | Evidence is weak or contradictory |

The **manipulation score** is a weighted combination of:
- Visual-temporal score (weight 0.55)
- Audio score (weight 0.30)
- Synchronisation score (weight 0.15)

If a modality is unavailable (e.g., no audio), its weight is redistributed
among the remaining modalities.

---

## Limitations

- The visual-temporal model was trained on a limited dataset (~400 videos).
  It may generalise poorly to deepfake methods not present in training.
- SyncNet was trained in a self-supervised manner. Its synchronisation
  confidence is a relative measure, not a calibrated probability.
- The system cannot detect all types of manipulation. It is designed for
  face-swap and voice-synthesis deepfakes.
- Results are model-based forensic assessments and **not** definitive proof
  of manipulation or authenticity.

---

## Project structure

```
realitics/
├── main.py                 # CLI entry point
├── config.py               # All settings in one place
├── requirements.txt
├── README.md
├── models/
│   ├── xception.py         # Xception41 feature extractor
│   ├── bilstm.py           # BiLSTM temporal classifier
│   ├── audio_cnn.py        # Audio CNN
│   └── syncnet.py          # SyncNet
├── preprocessing/
│   ├── video.py            # Frame extraction
│   ├── face.py             # MTCNN face detection
│   ├── audio.py            # Audio CNN preprocessing (separate from SyncNet)
│   └── lipsync.py          # SyncNet-specific preprocessing
├── inference/
│   ├── visual_temporal.py  # Xception → BiLSTM pipeline
│   ├── audio.py            # Audio CNN inference
│   ├── sync.py             # SyncNet offset analysis
│   └── pipeline.py         # RealiticsDetector (main orchestrator)
├── explanation/
│   ├── evidence.py         # Standardised evidence objects
│   └── engine.py           # Deterministic explanation generator
├── utils/
│   ├── checkpoint.py       # Checkpoint loading / validation
│   ├── serialization.py    # JSON helpers
│   ├── video_utils.py
│   └── audio_utils.py
├── checkpoints/            # Place trained .pt / .pth files here
└── results/                # JSON outputs saved here
```
