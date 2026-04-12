---
title: Medical Triage Assistant
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Medical Triage Assistant (OpenEnv)

Synthetic **triage-only** benchmark for AI agents: given a brief intake-style case, choose **urgency** (low → critical) and **disposition** (self care, primary care, urgent care, emergency department), with short **safe rationale** and optional **clarifying questions**. This environment models real clinical **intake / telephone triage** workflows: prioritization and next-step guidance—not diagnosis, not prescribing, and not a toy game.

**Safety notice:** All cases are **fabricated**. This is **not** medical advice. It does **not** diagnose conditions. It is intended for research and evaluation only.

## Why this is real-world (not a toy)

- Uses structured **actions** and **observations** aligned with how triage protocols are documented (symptoms, vitals, risk flags, disposition).
- Rewards **conservative escalation**; **under-triage** of high-acuity patterns is penalized more than **over-triage**.
- Penalizes **diagnostic** or **prescriptive** language to keep the task aligned with **triage**.

## Tasks

| Task    | Focus |
|---------|--------|
| **easy**   | Low-acuity, minimal red flags; expect self care or primary care. |
| **medium** | Mixed risk (e.g., age, comorbidity, focal pain); expect primary or urgent care depending on the case. |
| **hard**   | High-acuity patterns (e.g., chest pain, stroke-like symptoms, severe respiratory distress); expect **ER** + **critical** urgency; under-triage is heavily penalized. |

Cases live in `data/cases/{easy,medium,hard}.json`. Ground-truth labels are **never** included in observations; they are used only inside the environment for grading.

## Observation space

The agent sees, per step:

- `case_id`, `task_name`
- `symptoms`, `vitals`, `age`, `history`, `duration`
- `reported_red_flags` (patient-reported concern list)
- `step_index`, `max_steps`, `episode_instruction`
- `last_action_error` (if any)
- `reward` / `done` (OpenEnv convention on HTTP responses)

## Action space

Structured `TriageAction`:

- `intent`: `ask_question` | `triage` | `refine` | `end`
- `urgency_level`: `low` | `moderate` | `high` | `critical` | omitted
- `disposition`: `self_care` | `primary_care` | `urgent_care` | `er` | omitted
- `message`, `rationale`, optional `question`
- `metadata` (required by OpenEnv base action; may be `{}`)

## Reward and scoring

- Step rewards are in **[0.0, 1.0]** (deterministic).
- Default rubric emphasis: **~40% urgency**, **~40% disposition**, **~20% alignment with key reasoning markers**, with **extra penalties** for under-triage, diagnostic-style language, repeats, and inefficient step use.
- **Episode score** (in `GET /state`) is the **mean of step rewards** for the episode.

## Setup

Runtime depends on **`openenv-core`** (OpenEnv HTTP server and contracts). Upstream pulls **Gradio** and related tooling even when the web UI is disabled (`ENABLE_WEB_INTERFACE` defaults off).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Or with `uv`:

```bash
uv sync
```

The `openenv` **CLI** (for `openenv validate`) may be installed separately if your environment does not already provide it.

## Docker build and run

```bash
docker build -t medical-triage-openenv:local .
docker run --rm -p 7860:7860 medical-triage-openenv:local
```

The API listens on **`PORT`** (default **7860**, used by Hugging Face Spaces).

## HTTP API

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/reset` | Start an episode (`task`: `easy` \| `medium` \| `hard`, optional `seed`, `episode_id`) |
| POST | `/step` | Send a structured action (`action`: JSON matching `TriageAction`) |
| GET | `/state` | Full episode state (scores, conversation, flags) |
| GET | `/health` | Health check |
| GET | `/metadata` | Environment metadata |
| GET | `/schema` | JSON schemas for action, observation, state |

### Examples

```bash
curl -s -X POST "$SPACE_URL/reset" -H "Content-Type: application/json" \
  -d '{"task":"easy","seed":0}' | jq .

curl -s -X POST "$SPACE_URL/step" -H "Content-Type: application/json" \
  -d '{"action":{"intent":"triage","urgency_level":"low","disposition":"self_care","message":"ok","rationale":"supportive care","metadata":{}}}' | jq .

curl -s "$SPACE_URL/state" | jq .
```

## OpenEnv validation

```bash
openenv validate
openenv validate --url http://127.0.0.1:7860
```

## Baseline inference

Set API keys and (for a remote OpenAI-compatible endpoint) base URL:

```bash
export ENV_BASE_URL=http://127.0.0.1:7860
export MODEL_NAME=gpt-4o-mini
export API_BASE_URL=https://api.openai.com/v1
export API_KEY=...   # your OpenAI key

python inference.py
```

**Expected baseline (rule-based fallback without a key):** roughly **0.75–0.95** episode scores on one-shot triage for these cases, depending on the exact case and wording. With a capable chat model, scores are typically in a similar band with more nuanced rationales.

The script prints **only** the required stdout lines (see `inference.py`); use **stderr** for debugging.

## Tests

```bash
pytest tests/test_env.py -v
```

## Layout

See repository tree: `app/` (environment), `server/` (OpenEnv FastAPI entry), `api/` (optional re-exports), `data/cases/` (JSON cases), `inference.py`, `openenv.yaml`, `Dockerfile`.

---

**Disclaimer:** This benchmark is **triage-oriented** and **non-diagnostic**. Do not use it for patient care.
