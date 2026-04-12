"""Reward helpers (deterministic composition)."""

from __future__ import annotations

from app.models import TriageRewardBreakdown


def clip_reward(value: float) -> float:
    return max(0.0, min(1.0, value))


def apply_repeat_penalty(reward: float, breakdown: TriageRewardBreakdown) -> tuple[float, TriageRewardBreakdown]:
    breakdown.invalid_penalty = max(breakdown.invalid_penalty, 0.18)
    return clip_reward(reward - 0.18), breakdown
