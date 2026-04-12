"""Pydantic models for triage actions, observations, rewards, and state."""

from __future__ import annotations

from typing import Any, Literal, Optional

from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel, Field

Intent = Literal["ask_question", "triage", "refine", "end"]
Urgency = Literal["low", "moderate", "high", "critical"]
Disposition = Literal["self_care", "primary_care", "urgent_care", "er"]


class TriageAction(Action):
    """Structured triage action (triage-only; no diagnosis)."""

    intent: Intent
    urgency_level: Optional[Urgency] = None
    disposition: Optional[Disposition] = None
    message: str = ""
    rationale: str = ""
    question: Optional[str] = None


class TriageRewardBreakdown(BaseModel):
    """Per-step reward explanation."""

    urgency_component: float = 0.0
    disposition_component: float = 0.0
    signals_component: float = 0.0
    safety_component: float = 0.0
    efficiency_penalty: float = 0.0
    under_triage_penalty: float = 0.0
    diagnostic_penalty: float = 0.0
    invalid_penalty: float = 0.0


class TriageRewardInfo(BaseModel):
    """Reward details for logging (also attached to observation via allowed fields)."""

    value: float = Field(ge=0.0, le=1.0)
    breakdown: TriageRewardBreakdown = Field(default_factory=TriageRewardBreakdown)
    notes: str = ""


class TriageObservation(Observation):
    """What the agent sees for one step."""

    case_id: str
    task_name: str
    symptoms: str
    vitals: dict[str, Any]
    age: int
    history: str
    duration: str
    reported_red_flags: list[str] = Field(default_factory=list)
    step_index: int = 0
    max_steps: int = 5
    episode_instruction: str = ""
    last_action_error: Optional[str] = None
    reward_breakdown: Optional[TriageRewardBreakdown] = None


class TriageState(State):
    """Serializable server-side state."""

    task_name: str = "easy"
    case_id: str = ""
    terminal: bool = False
    cumulative_reward: float = 0.0
    last_action_error: Optional[str] = None
    conversation: list[dict[str, Any]] = Field(default_factory=list)
    episode_score: float = 0.0
    step_rewards: list[float] = Field(default_factory=list)
