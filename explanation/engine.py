"""
explanation/engine.py — Deterministic explanation engine.

Converts actual model outputs into human-readable summaries.
Does NOT use an LLM. Does NOT hallucinate specific artefacts.

The engine only states what the models actually measured:
    GOOD:  "The visual-temporal model assigned a high manipulation score."
    BAD:   "The jaw is distorted."  ← never generated here
"""

from typing import Dict, List, Optional, Tuple
from explanation.evidence import AllEvidence, EvidenceItem

# Severity ordering (highest → most suspicious)
_SEV_ORDER = {"high": 3, "medium": 2, "low": 1, "unavailable": 0}


def _sev_label(sev: str) -> str:
    return {"high": "HIGH", "medium": "MODERATE", "low": "LOW", "unavailable": "N/A"}.get(sev, sev.upper())


def _rank_evidence(items: List[EvidenceItem]) -> List[EvidenceItem]:
    """Sort evidence items by descending severity."""
    return sorted(
        [i for i in items if i.severity != "unavailable"],
        key=lambda x: _SEV_ORDER.get(x.severity, 0),
        reverse=True,
    )


def _modality_name(etype: str) -> str:
    return {
        "visual_temporal": "Visual-temporal analysis",
        "audio":           "Audio analysis",
        "synchronization": "Audio-visual synchronisation",
    }.get(etype, etype)


# ─────────────────────────────────────────────────────────────────────────────
#  Evidence aggregation & weighted score
# ─────────────────────────────────────────────────────────────────────────────


def aggregate_score(
    vt: Dict,
    aud: Dict,
    sync: Dict,
    w_visual: float = 0.55,
    w_audio: float  = 0.30,
    w_sync: float   = 0.15,
) -> Tuple[float, str]:
    """
    Compute a weighted manipulation score from available modalities.

    If a modality is unavailable, its weight is redistributed among
    the remaining modalities (never treated as evidence of REAL).

    Returns:
        (weighted_score, fusion_note)
    """
    contributions = []
    if vt.get("available") and vt.get("fake_score") is not None:
        contributions.append((vt["fake_score"], w_visual, "visual"))
    if aud.get("available") and aud.get("fake_score") is not None:
        contributions.append((aud["fake_score"], w_audio, "audio"))

    # SyncNet: convert sync quality to a suspicion score
    sync_score: Optional[float] = None
    if sync.get("available") and sync.get("confidence") is not None:
        conf = sync["confidence"]
        # confidence ∈ roughly [-1, 1]
        # GOOD  (conf ≥ 0.10) → sync_score = 0.15 (low suspicion)
        # BAD   (conf ≤ -0.05) → sync_score = 0.80 (high suspicion)
        # Map linearly from conf=[-0.3, 0.2] → suspicion=[0.85, 0.10]
        sync_score = float(max(0.10, min(0.90, 0.475 - conf * 1.5)))
        contributions.append((sync_score, w_sync, "sync"))

    if not contributions:
        return 0.5, "No modalities available — defaulting to 0.5 (UNCERTAIN)."

    total_weight  = sum(w for _, w, _ in contributions)
    weighted_sum  = sum(s * w for s, w, _ in contributions)
    final_score   = weighted_sum / total_weight

    used = ", ".join(label for _, _, label in contributions)
    note = f"Weighted score computed from: {used} (total weight={total_weight:.2f})."
    if total_weight < 0.99:
        note += " Note: one or more modalities unavailable; weights renormalised."

    return float(final_score), note


def classify(
    score: float,
    fake_thresh: float  = 0.65,
    real_thresh: float  = 0.35,
) -> str:
    """Map a manipulation score to a classification label."""
    if score >= fake_thresh:
        return "LIKELY_FAKE"
    if score <= real_thresh:
        return "LIKELY_REAL"
    return "UNCERTAIN"


def confidence_label(score: float, classification: str) -> str:
    """Convert score distance from thresholds into a confidence label."""
    if classification == "LIKELY_FAKE":
        dist = score - 0.65
    elif classification == "LIKELY_REAL":
        dist = 0.35 - score
    else:
        dist = min(abs(score - 0.65), abs(score - 0.35))

    if dist >= 0.20:
        return "HIGH"
    if dist >= 0.10:
        return "MODERATE"
    return "LOW"


# ─────────────────────────────────────────────────────────────────────────────
#  Explanation text generation
# ─────────────────────────────────────────────────────────────────────────────


def generate_explanation(
    evidence: AllEvidence,
    final_score: float,
    classification: str,
) -> Dict:
    """
    Generate a deterministic, evidence-grounded explanation.

    Returns:
        {
            "summary": str,
            "points": list[str],
            "ranked_evidence": list[{"modality", "severity", "description"}],
        }
    """
    ranked = _rank_evidence(evidence.items)
    unavailable = [i for i in evidence.items if i.severity == "unavailable"]

    # Summary sentence
    cls_human = {
        "LIKELY_FAKE": "likely manipulated",
        "LIKELY_REAL": "likely authentic",
        "UNCERTAIN":   "of uncertain authenticity",
    }.get(classification, classification)

    if classification == "UNCERTAIN":
        summary = (
            f"The video was classified as {cls_human} (manipulation score: "
            f"{final_score:.2f}). The available evidence is insufficient or "
            f"contradictory to reach a confident determination."
        )
    else:
        n_suspicious = sum(1 for i in ranked if i.severity in ("high", "medium"))
        summary = (
            f"The video was classified as {cls_human} "
            f"(manipulation score: {final_score:.2f}). "
        )
        if n_suspicious >= 2:
            summary += (
                "Multiple independent analysis components produced suspicious evidence."
            )
        elif n_suspicious == 1:
            summary += "One analysis component produced suspicious evidence."
        else:
            summary += "No strongly suspicious evidence was detected."

    # Bullet points
    points: List[str] = []

    for item in ranked:
        points.append(item.description)

    if unavailable:
        unavail_names = ", ".join(_modality_name(i.type) for i in unavailable)
        points.append(
            f"The following modalities were unavailable and not included in the "
            f"final assessment: {unavail_names}."
        )

    # Ranked evidence list (for JSON output)
    ranked_ev = [
        {
            "modality":    _modality_name(i.type),
            "severity":    _sev_label(i.severity),
            "description": i.description,
        }
        for i in evidence.items
    ]

    return {
        "summary": summary,
        "points":  points,
        "ranked_evidence": ranked_ev,
    }
