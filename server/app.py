"""FastAPI app for the Medical Triage Assistant (OpenEnv-compatible)."""

from __future__ import annotations

import os

import uvicorn
from openenv.core.env_server.http_server import create_app

from app.env import triage_env_factory
from app.models import TriageAction, TriageObservation, TriageState

app = create_app(
    triage_env_factory,
    TriageAction,
    TriageObservation,
    env_name="medical_triage_assistant",
    max_concurrent_envs=1,
)

# OpenEnv registers GET /state with response_model=State, which drops extended fields.
app.router.routes = [
    r
    for r in app.router.routes
    if not (
        getattr(r, "path", None) == "/state"
        and "GET" in getattr(r, "methods", set())
    )
]


@app.get(
    "/state",
    response_model=TriageState,
    tags=["State Management"],
    summary="Get current environment state",
    description="Returns full triage episode state including scores and conversation.",
)
def get_triage_state() -> TriageState:
    env = triage_env_factory()
    try:
        return env.state
    finally:
        env.close()


def main(host: str = "0.0.0.0", port: int | None = None) -> None:
    listen = port if port is not None else int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host=host, port=listen)


if __name__ == "__main__":
    main()
