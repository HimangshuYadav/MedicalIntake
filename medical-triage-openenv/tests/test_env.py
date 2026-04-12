"""Tests for triage environment, models, API, and determinism."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.env import TriageEnvironment
from app.models import TriageAction, TriageObservation, TriageState
from app.tasks.grader import grade_step
from app.state import EpisodeContext
from app.tasks.easy import load_easy_cases
from app.tasks.hard import load_hard_cases
from app.tasks.medium import load_medium_cases
from server.app import app


def test_models_validate() -> None:
    a = TriageAction(
        intent="triage",
        urgency_level="low",
        disposition="self_care",
        message="ok",
        rationale="rest and fluids",
        metadata={},
    )
    assert a.intent == "triage"
    o = TriageObservation(
        case_id="x",
        task_name="easy",
        symptoms="s",
        vitals={"hr": 70},
        age=30,
        history="h",
        duration="1d",
        done=False,
        reward=0.5,
        metadata={},
    )
    assert o.reward == 0.5


def test_reset_step_state() -> None:
    env = TriageEnvironment()
    obs = env.reset(seed=0, task="easy")
    assert isinstance(obs, TriageObservation)
    assert obs.case_id
    st = env.state
    assert isinstance(st, TriageState)
    assert st.step_count == 0
    step = env.step(
        TriageAction(
            intent="triage",
            urgency_level="low",
            disposition="self_care",
            message="Self-care with monitoring.",
            rationale="hydration rest OTC supportive care",
            metadata={},
        )
    )
    assert step.done is True
    assert 0.0 <= (step.reward or 0) <= 1.0
    assert env.state.terminal is True


def test_state_serializable() -> None:
    env = TriageEnvironment()
    env.reset(task="medium", seed=1)
    env.step(
        TriageAction(
            intent="ask_question",
            question="Any fever spikes overnight?",
            message="clarify",
            rationale="diabetes dehydration",
            metadata={},
        )
    )
    s = env.state
    raw = s.model_dump()
    json.dumps(raw)


def test_three_tasks_scores_bounded() -> None:
    for loader in (load_easy_cases, load_medium_cases, load_hard_cases):
        cases = loader()
        assert len(cases) >= 1
        c = cases[0]
        ctx = EpisodeContext(case=c)
        action = TriageAction(
            intent="triage",
            urgency_level=c.ground_truth.urgency,  # type: ignore[arg-type]
            disposition=c.ground_truth.disposition,  # type: ignore[arg-type]
            message="ok",
            rationale=" ".join(c.ground_truth.reasoning_markers),
            metadata={},
        )
        r, _, _ = grade_step(ctx, action)
        assert 0.0 <= r <= 1.0


def test_grading_deterministic() -> None:
    c = load_easy_cases()[0]
    ctx = EpisodeContext(case=c)
    action = TriageAction(
        intent="triage",
        urgency_level="low",
        disposition="self_care",
        message="m",
        rationale="hydration rest",
        metadata={},
    )
    a1 = grade_step(ctx, action)[0]
    ctx2 = EpisodeContext(case=c)
    a2 = grade_step(ctx2, action)[0]
    assert a1 == a2


def test_invalid_like_under_triage() -> None:
    c = load_hard_cases()[0]
    ctx = EpisodeContext(case=c)
    bad = TriageAction(
        intent="triage",
        urgency_level="low",
        disposition="self_care",
        message="x",
        rationale="seems fine",
        metadata={},
    )
    r, _, _ = grade_step(ctx, bad)
    assert r < 0.5


def test_api_routes() -> None:
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json().get("status") == "healthy"
    m = client.get("/metadata")
    assert m.status_code == 200
    assert "name" in m.json()
    sc = client.get("/schema")
    assert sc.status_code == 200
    body = sc.json()
    assert "action" in body and "observation" in body and "state" in body
    r = client.post("/reset", json={"task": "easy", "seed": 0})
    assert r.status_code == 200
    step = client.post(
        "/step",
        json={
            "action": {
                "intent": "triage",
                "urgency_level": "low",
                "disposition": "self_care",
                "message": "ok",
                "rationale": "hydration rest",
                "metadata": {},
            }
        },
    )
    assert step.status_code == 200
    st = client.get("/state")
    assert st.status_code == 200
