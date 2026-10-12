"""
explanation/evidence.py — Standardised evidence objects.

All model outputs are converted to a common evidence structure before
being passed to the explanation engine and the final aggregator.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class EvidenceItem:
    """A single piece of evidence from one analysis component."""
    type: str          # "visual_temporal" | "audio" | "synchronization"
    severity: str      # "high" | "medium" | "low" | "unavailable"
    description: str


@dataclass
class AllEvidence:
    """Container for evidence from all modalities."""
    visual_temporal: Dict = field(default_factory=dict)
    audio: Dict           = field(default_factory=dict)
    sync: Dict            = field(default_factory=dict)
    items: List[EvidenceItem] = field(default_factory=list)


def build_visual_evidence_item(vt: Dict) -> EvidenceItem:
    """Translate a visual-temporal result dict into an EvidenceItem."""
    if not vt.get("available"):
        return EvidenceItem(
            type="visual_temporal",
            severity="unavailable",
            description=(
                vt.get("error") or
                "Visual-temporal analysis could not be completed."
            ),
        )

    score = vt["fake_score"]
    sev   = vt["severity"]

    if sev == "high":
        desc = (
            f"The visual-temporal model assigned a high manipulation score "
            f"({score:.2f}) to the analysed facial sequence across "
            f"{vt['faces_detected']} detected face(s)."
        )
    elif sev == "medium":
        desc = (
            f"The visual-temporal model produced an elevated manipulation score "
            f"({score:.2f}). The evidence is notable but not conclusive on its own."
        )
    else:
        desc = (
            f"The visual-temporal model produced a low manipulation score "
            f"({score:.2f}), suggesting the facial sequence is consistent with "
            f"authentic video."
        )

    return EvidenceItem(type="visual_temporal", severity=sev, description=desc)


def build_audio_evidence_item(aud: Dict) -> EvidenceItem:
    """Translate an audio result dict into an EvidenceItem."""
    if not aud.get("available"):
        return EvidenceItem(
            type="audio",
            severity="unavailable",
            description=(
                aud.get("error") or
                "Audio analysis was not performed (no audio track found)."
            ),
        )

    score  = aud["fake_score"]
    sev    = aud["severity"]
    n_segs = aud["segments_analyzed"]
    n_susp = aud["segments_suspicious"]

    if sev == "high":
        desc = (
            f"The audio model produced elevated manipulation scores (mean={score:.2f}) "
            f"across {n_segs} segment(s), with {n_susp} segment(s) above the "
            f"suspicion threshold."
        )
    elif sev == "medium":
        desc = (
            f"The audio model produced a moderate manipulation score (mean={score:.2f}) "
            f"across {n_segs} segment(s), with {n_susp} segment(s) above the "
            f"suspicion threshold."
        )
    else:
        desc = (
            f"The audio model produced a low manipulation score (mean={score:.2f}) "
            f"across {n_segs} segment(s). No significant audio manipulation "
            f"indicators were detected."
        )

    return EvidenceItem(type="audio", severity=sev, description=desc)


def build_sync_evidence_item(sync: Dict) -> EvidenceItem:
    """Translate a SyncNet result dict into an EvidenceItem."""
    if not sync.get("available"):
        return EvidenceItem(
            type="synchronization",
            severity="unavailable",
            description=(
                sync.get("error") or
                "Audio-visual synchronisation analysis was not performed."
            ),
        )

    conf = sync["confidence"]
    qual = sync["sync_quality"]
    sev  = sync["severity"]

    if qual == "GOOD":
        desc = (
            f"The synchronisation model found good alignment between mouth "
            f"movement and speech (confidence={conf:.3f}), consistent with "
            f"natural video."
        )
    elif qual == "POOR":
        desc = (
            f"The synchronisation model detected reduced alignment between mouth "
            f"movement and speech (confidence={conf:.3f}). This may indicate "
            f"audio or video manipulation."
        )
    else:
        desc = (
            f"The synchronisation model found moderate alignment between mouth "
            f"movement and speech (confidence={conf:.3f})."
        )

    return EvidenceItem(type="synchronization", severity=sev, description=desc)


def compile_evidence(vt: Dict, aud: Dict, sync: Dict) -> AllEvidence:
    """Build a complete AllEvidence object from the three modality results."""
    ev = AllEvidence(visual_temporal=vt, audio=aud, sync=sync)
    ev.items = [
        build_visual_evidence_item(vt),
        build_audio_evidence_item(aud),
        build_sync_evidence_item(sync),
    ]
    return ev
