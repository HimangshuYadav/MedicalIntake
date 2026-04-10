"""Triage gym-style environment."""

from __future__ import annotations

from typing import Any, Callable, Optional

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from app.models import TriageAction, TriageObservation, TriageState
from app.reward import apply_repeat_penalty, clip_reward
from app.state import EpisodeContext, LoadedCase
from app.tasks.easy import load_easy_cases
from app.tasks.grader import detect_repeat, grade_step
from app.tasks.hard import load_hard_cases
from app.tasks.medium import load_medium_cases

_TASK_LOADERS: dict[str, Callable[[], list[LoadedCase]]] = {
    "easy": load_easy_cases,
    "medium": load_medium_cases,
    "hard": load_hard_cases,
}

_GLOBAL_ENV: Optional["TriageEnvironment"] = None


def triage_env_factory() -> "TriageEnvironment":
    """Singleton factory so OpenEnv HTTP reset/step share one episode instance."""
    global _GLOBAL_ENV
    if _GLOBAL_ENV is None:
        _GLOBAL_ENV = TriageEnvironment()
    return _GLOBAL_ENV


class TriageEnvironment(Environment[TriageAction, TriageObservation, TriageState]):
    """Synthetic medical intake triage (prioritization only, not diagnosis)."""

    SUPPORTS_CONCURRENT_SESSIONS = False

    def __init__(self) -> None:
        super().__init__()
        self._ctx: Optional[EpisodeContext] = None
        self._episode_id: Optional[str] = None
        self._task_name: str = "easy"

    def close(self) -> None:
        """HTTP layer calls close each request; keep singleton state intact."""
        return

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="medical_triage_assistant",
            description=(
                "Synthetic triage intake benchmark: urgency, disposition, and safe next steps. "
                "Not for diagnosis or treatment decisions."
            ),
            version="1.0.0",
        )

    @property
    def state(self) -> TriageState:
        if self._ctx is None:
            return TriageState(
                episode_id=self._episode_id,
                step_count=0,
                task_name=self._task_name,
                terminal=True,
                last_action_error="not_initialized",
            )
        score = self._episode_score()
        return TriageState(
            episode_id=self._episode_id,
            step_count=self._ctx.step_count,
            task_name=self._ctx.case.task_name,
            case_id=self._ctx.case.case_id,
            terminal=self._ctx.terminal,
            cumulative_reward=clip_reward(self._ctx.cumulative_reward),
            last_action_error=self._ctx.last_action_error,
            conversation=list(self._ctx.conversation),
            episode_score=score,
            step_rewards=list(self._ctx.step_rewards),
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task: str = "easy",
        **kwargs: Any,
    ) -> TriageObservation:
        self._reset_rubric()
        if task not in _TASK_LOADERS:
            raise ValueError(f"Unknown task: {task}. Expected one of {list(_TASK_LOADERS)}")
        cases = _TASK_LOADERS[task]()
        if not cases:
            raise RuntimeError(f"No cases for task {task}")
        s = 0 if seed is None else int(seed)
        case = cases[s % len(cases)]
        self._episode_id = episode_id or f"{case.case_id}-{s}"
        self._task_name = task
        self._ctx = EpisodeContext(case=case, step_count=0, max_steps=5, terminal=False)
        self._ctx.last_action_error = None
        return self._build_observation(reward=None, done=False, last_error=None)

    def step(
        self,
        action: TriageAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> TriageObservation:
        if self._ctx is None or self._ctx.terminal:
            raise RuntimeError("Environment not reset or already terminal")

        self._ctx.step_count += 1
        self._ctx.last_action_error = None

        if detect_repeat(self._ctx, action):
            self._ctx.repeat_strikes += 1
            r, bd, notes = grade_step(self._ctx, action)
            r, bd = apply_repeat_penalty(r, bd)
        else:
            r, bd, notes = grade_step(self._ctx, action)

        r = clip_reward(r)
        self._ctx.step_rewards.append(r)
        self._ctx.cumulative_reward += r

        done = False
        if action.intent == "triage" and action.urgency_level and action.disposition:
            done = True
        elif action.intent == "end":
            done = True
        elif self._ctx.step_count >= self._ctx.max_steps:
            done = True

        self._ctx.terminal = done
        self._ctx.conversation.append(
            {
                "step": self._ctx.step_count,
                "intent": action.intent,
                "message": action.message[:500],
                "reward": round(r, 4),
                "notes": notes,
            }
        )

        return self._build_observation(
            reward=r,
            done=done,
            last_error=self._ctx.last_action_error,
            breakdown=bd,
        )

    def _episode_score(self) -> float:
        if not self._ctx or not self._ctx.step_rewards:
            return 0.0
        return clip_reward(sum(self._ctx.step_rewards) / len(self._ctx.step_rewards))

    def _build_observation(
        self,
        *,
        reward: Optional[float],
        done: bool,
        last_error: Optional[str],
        breakdown: Optional[Any] = None,
    ) -> TriageObservation:
        assert self._ctx is not None
        c = self._ctx.case
        return TriageObservation(
            case_id=c.case_id,
            task_name=c.task_name,
            symptoms=c.symptoms,
            vitals=c.vitals,
            age=c.age,
            history=c.history,
            duration=c.duration,
            reported_red_flags=list(c.reported_red_flags),
            step_index=self._ctx.step_count,
            max_steps=self._ctx.max_steps,
            episode_instruction=(
                "Triage only: decide urgency and disposition (self_care, primary_care, urgent_care, er). "
                "Do not diagnose or prescribe. Ask a focused question, refine, or submit triage."
            ),
            last_action_error=last_error,
            done=done,
            reward=reward,
            reward_breakdown=breakdown,
        )
