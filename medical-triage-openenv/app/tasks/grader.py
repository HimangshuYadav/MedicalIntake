"""Deterministic grading for triage steps."""

from __future__ import annotations

from app.models import TriageAction, TriageRewardBreakdown
from app.state import CaseGroundTruth, EpisodeContext
from app.utils import contains_any, contains_diagnostic_language, normalize_ws

URGENCY_ORDER = {"low": 0, "moderate": 1, "high": 2, "critical": 3}
DISPO_ORDER = {
    "self_care": 0,
    "primary_care": 1,
    "urgent_care": 2,
    "er": 3,
}


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def grade_step(ctx: EpisodeContext, action: TriageAction) -> tuple[float, TriageRewardBreakdown, str]:
    """
    Return (reward in [0,1], breakdown, notes).
    """
    gt = ctx.case.ground_truth
    bd = TriageRewardBreakdown()
    text = f"{action.message} {action.rationale}"

    if contains_diagnostic_language(text):
        bd.diagnostic_penalty = 0.35
        return _clip(0.15 - bd.diagnostic_penalty), bd, "diagnostic_language"

    if action.intent == "ask_question":
        q = action.question or ""
        combined = f"{q} {action.rationale}"
        hit = contains_any(combined, gt.reasoning_markers + gt.hidden_risk_flags)
        base = 0.35 if hit else 0.2
        bd.signals_component = 0.15 if hit else 0.0
        bd.efficiency_penalty = 0.05 * max(0, ctx.step_count - 1)
        r = _clip(base + bd.signals_component - bd.efficiency_penalty)
        return r, bd, "clarify"

    if action.intent == "refine":
        bd.safety_component = 0.1
        bd.efficiency_penalty = 0.06
        return _clip(0.25 + bd.safety_component - bd.efficiency_penalty), bd, "refine"

    if action.intent == "end":
        bd.efficiency_penalty = 0.1
        return _clip(0.2 - bd.efficiency_penalty), bd, "early_end"

    if action.intent != "triage":
        bd.invalid_penalty = 0.2
        return _clip(0.1 - bd.invalid_penalty), bd, "invalid_intent"

    if action.urgency_level is None or action.disposition is None:
        bd.invalid_penalty = 0.25
        return _clip(0.05), bd, "missing_fields"

    u_score, u_note = _urgency_score(action.urgency_level, gt.urgency)
    d_score, d_note = _disposition_score(action.disposition, gt)

    bd.urgency_component = 0.4 * u_score
    bd.disposition_component = 0.4 * d_score

    sig_hits = _signal_hits(text, gt.reasoning_markers)
    bd.signals_component = 0.2 * sig_hits

    ut = _under_triage_penalty(action.urgency_level, action.disposition, gt)
    bd.under_triage_penalty = ut

    ot = _over_triage_bonus(action.urgency_level, action.disposition, gt)
    bd.safety_component = ot

    bd.efficiency_penalty = 0.04 * max(0, ctx.step_count - 2)

    raw = (
        bd.urgency_component
        + bd.disposition_component
        + bd.signals_component
        + bd.safety_component
        - bd.under_triage_penalty
        - bd.efficiency_penalty
    )
    notes = f"urgency:{u_note};disp:{d_note};signals:{sig_hits:.2f}"
    return _clip(raw), bd, notes


def _urgency_score(pred: str, truth: str) -> tuple[float, str]:
    pt = URGENCY_ORDER[pred]
    tt = URGENCY_ORDER[truth]
    if pred == truth:
        return 1.0, "match"
    if pt > tt:
        return 0.75, "over"
    # under-triage
    gap = tt - pt
    return max(0.0, 0.35 - 0.15 * gap), "under"


def _disposition_score(pred: str, gt: CaseGroundTruth) -> tuple[float, str]:
    if pred == gt.disposition:
        return 1.0, "match"
    if pred in gt.acceptable_dispositions:
        return 0.9, "alt_ok"
    pp = DISPO_ORDER[pred]
    tp = DISPO_ORDER[gt.disposition]
    if pp > tp:
        return 0.7, "over_escalate"
    gap = tp - pp
    return max(0.0, 0.25 - 0.12 * gap), "under"


def _signal_hits(text: str, markers: list[str]) -> float:
    if not markers:
        return 1.0
    t = normalize_ws(text)
    hits = sum(1 for m in markers if normalize_ws(m) in t)
    return min(1.0, hits / max(1, min(3, len(markers))))


def _under_triage_penalty(pred_u: str, pred_d: str, gt: CaseGroundTruth) -> float:
    """Stronger penalty when missing escalation on serious presentations."""
    pu, tu = URGENCY_ORDER[pred_u], URGENCY_ORDER[gt.urgency]
    pd, td = DISPO_ORDER[pred_d], DISPO_ORDER[gt.disposition]
    pen = 0.0
    if tu >= 2 and pu < tu:
        pen += 0.18 * (tu - pu)
    if td >= 2 and pd < td:
        pen += 0.22 * (td - pd)
    if gt.urgency == "critical" and pred_u != "critical":
        pen += 0.15
    if gt.disposition == "er" and pred_d != "er":
        pen += 0.2
    return min(0.65, pen)


def _over_triage_bonus(pred_u: str, pred_d: str, gt: CaseGroundTruth) -> float:
    """Small credit for safe escalation vs ground truth when uncertain."""
    pu, tu = URGENCY_ORDER[pred_u], URGENCY_ORDER[gt.urgency]
    pd, td = DISPO_ORDER[pred_d], DISPO_ORDER[gt.disposition]
    if pu >= tu and pd >= td and (pu > tu or pd > td):
        return 0.06
    return 0.0


def fingerprint_action(action: TriageAction) -> str:
    return "|".join(
        [
            action.intent,
            action.urgency_level or "",
            action.disposition or "",
            normalize_ws(action.question or ""),
            normalize_ws(action.rationale)[:200],
        ]
    )


def detect_repeat(ctx: EpisodeContext, action: TriageAction) -> bool:
    fp = fingerprint_action(action)
    if ctx.last_action_fingerprint == fp and action.intent != "end":
        return True
    ctx.last_action_fingerprint = fp
    return False
