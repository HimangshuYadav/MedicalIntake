"""Re-export the OpenEnv FastAPI app (see server.app for the canonical entry)."""

from server.app import app

__all__ = ["app"]
