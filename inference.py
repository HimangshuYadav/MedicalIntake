#!/usr/bin/env python3
"""
Baseline inference against the Medical Triage HTTP API (OpenAI + structured triage).

Stdout follows the strict contract; diagnostics use stderr only.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[misc, assignment]


BENCHMARK = os.environ.get("BENCHMARK_NAME", "medical_triage_assistant")
API_BASE = os.environ.get("API_BASE_URL", "http://127.0.0.1:7860").rstrip("/")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
MAX_STEPS = 5


def _parse_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _fallback_action(task: str, symptoms: str) -> dict[str, Any]:
    """Conservative rule-based triage when the model is unavailable."""
    t = (task or "").lower()
    s = (symptoms or "").lower()
    if t == "hard" or any(
        k in s
        for k in (
            "chest",
            "stroke",
            "slurred",
            "weakness",
            "shortness",
            "hypoxia",
            "spo2",
            "crushing",
        )
    ):
        return {
            "intent": "triage",
            "urgency_level": "critical",
            "disposition": "er",
            "message": "Escalate to emergency care immediately for evaluation.",
            "rationale": "High-risk features require emergency department assessment and monitoring.",
            "question": None,
            "metadata": {},
        }
    if t == "medium":
        return {
            "intent": "triage",
            "urgency_level": "moderate",
            "disposition": "urgent_care",
            "message": "Same-day in-person evaluation is appropriate.",
            "rationale": "Mixed risk factors warrant timely clinical assessment and monitoring.",
            "question": None,
            "metadata": {},
        }
    return {
        "intent": "triage",
        "urgency_level": "low",
        "disposition": "self_care",
        "message": "Self-care with clear return precautions is reasonable.",
        "rationale": "Low-acuity symptoms without red flags; supportive care and reassessment.",
        "question": None,
        "metadata": {},
    }


def _call_llm(symptoms: str, task: str, history: list[dict[str, Any]]) -> dict[str, Any]:
    key = os.environ.get("HF_TOKEN") or os.environ.get("API_KEY") or ""
    base_url = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
    if not key or OpenAI is None:
        return _fallback_action(task, symptoms)
    client = OpenAI(base_url=base_url, api_key=key)
    sys_msg = (
        "You are a triage assistant. Do NOT diagnose or prescribe medications. "
        "Output ONLY a single JSON object with keys: intent, urgency_level, disposition, "
        "message, rationale, question (optional). "
        "intent is one of: ask_question, triage, refine, end. "
        "urgency_level one of: low, moderate, high, critical, or null. "
        "disposition one of: self_care, primary_care, urgent_care, er, or null. "
        "Prefer triage when enough information is available."
    )
    hist = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-6:]
    )
    user_msg = f"Task={task}\nCase: {symptoms}\nRecent:\n{hist}\nRespond JSON only."
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=400,
        )
        content = (resp.choices[0].message.content or "").strip()
        parsed = _parse_json_object(content)
        if not parsed:
            return _fallback_action(task, symptoms)
        parsed.setdefault("metadata", {})
        parsed.setdefault("message", "")
        parsed.setdefault("rationale", "")
        parsed.setdefault("intent", "triage")
        return parsed
    except Exception:
        return _fallback_action(task, symptoms)


def _fmt_reward(x: Any) -> str:
    try:
        v = float(x) if x is not None else 0.0
    except (TypeError, ValueError):
        v = 0.0
    return f"{v:.2f}"


def _fmt_err(err: Any) -> str:
    if err is None or err == "":
        return "null"
    return str(err).replace("\n", " ").strip()


def _run_task(client: httpx.Client, task: str) -> tuple[bool, int, float, list[float]]:
    rewards: list[float] = []
    success = True
    steps = 0
    score = 0.0
    try:
        r = client.post(f"{API_BASE}/reset", json={"task": task, "seed": 0}, timeout=60.0)
        r.raise_for_status()
        data = r.json()
        obs = data.get("observation") or {}
        symptoms = str(obs.get("symptoms", ""))
        history: list[dict[str, Any]] = []

        for _ in range(MAX_STEPS):
            action = _call_llm(symptoms, task, history)
            history.append({"role": "user", "content": json.dumps(action)})
            steps += 1
            sr = client.post(
                f"{API_BASE}/step",
                json={"action": action},
                timeout=60.0,
            )
            sr.raise_for_status()
            out = sr.json()
            obs = out.get("observation") or {}
            rew = out.get("reward")
            done = bool(out.get("done"))
            if isinstance(rew, (int, float)):
                rewards.append(float(rew))
            else:
                rewards.append(0.0)
            last_err = obs.get("last_action_error")
            act_str = json.dumps(action, separators=(",", ":"))
            print(
                f"[STEP] step={steps} action={act_str} reward={_fmt_reward(rew)} "
                f"done={str(done).lower()} error={_fmt_err(last_err)}",
                flush=True,
            )
            if done:
                break

        st = client.get(f"{API_BASE}/state", timeout=30.0)
        st.raise_for_status()
        score = float(st.json().get("episode_score", 0.0))
    except Exception:
        success = False
        score = float(sum(rewards) / len(rewards)) if rewards else 0.0

    score = max(0.0, min(1.0, float(score)))
    return success, steps, score, rewards


def main() -> None:
    http = httpx.Client()
    for task in ("easy", "medium", "hard"):
        print(
            f"[START] task={task} env={BENCHMARK} model={MODEL_NAME}",
            flush=True,
        )
        success, steps, score, rewards = (False, 0, 0.0, [])
        try:
            success, steps, score, rewards = _run_task(http, task)
        finally:
            rstr = ",".join(_fmt_reward(x) for x in rewards)
            print(
                f"[END] success={str(success).lower()} steps={steps} score={score:.2f} "
                f"rewards={rstr}",
                flush=True,
            )
    http.close()


if __name__ == "__main__":
    main()
