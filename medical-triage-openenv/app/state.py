"""Internal episode context (not the OpenEnv HTTP State model — see app.models.TriageState)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CaseGroundTruth:
    urgency: str
    disposition: str
    acceptable_dispositions: list[str]
    reasoning_markers: list[str]
    hidden_risk_flags: list[str] = field(default_factory=list)


@dataclass
class LoadedCase:
    case_id: str
    task_name: str
    symptoms: str
    vitals: dict[str, Any]
    age: int
    history: str
    duration: str
    reported_red_flags: list[str]
    ground_truth: CaseGroundTruth


@dataclass
class EpisodeContext:
    case: LoadedCase
    step_count: int = 0
    max_steps: int = 5
    terminal: bool = False
    cumulative_reward: float = 0.0
    step_rewards: list[float] = field(default_factory=list)
    conversation: list[dict[str, Any]] = field(default_factory=list)
    last_action_error: Optional[str] = None
    last_action_fingerprint: Optional[str] = None
    repeat_strikes: int = 0
