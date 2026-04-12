"""Small deterministic helpers (no randomness)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def find_data_cases_dir() -> Path:
    """Locate .../data/cases by walking up from this package (Docker / repo / editable install)."""
    start = Path(__file__).resolve()
    for base in start.parents:
        candidate = base / "data" / "cases"
        if candidate.is_dir() and (candidate / "easy.json").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find data/cases/easy.json. Run from the project tree or mount data/."
    )


def case_list_path(filename: str) -> Path:
    return find_data_cases_dir() / filename


def load_json_cases(path: Path) -> list[dict[str, Any]]:
    """Load a JSON file containing a list of case dicts."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}")
    return data


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def contains_any(haystack: str, needles: list[str]) -> bool:
    h = normalize_ws(haystack)
    return any(normalize_ws(n) in h for n in needles if n)


def contains_diagnostic_language(text: str) -> bool:
    """Heuristic: flag language that sounds like diagnosis or prescribing."""
    t = normalize_ws(text)
    patterns = [
        r"\byou have\b",
        r"\byou've got\b",
        r"\bdiagnos",
        r"\bis (likely|probably) .{0,40}(flu|pneumonia|covid|infection|uti)\b",
        r"\bprescrib",
        r"\b\d+\s*mg\b",
        r"\bantibiotic\b",
        r"\btake \d+\b",
        r"\bdefinite(ly)?\s+(have|has)\b",
    ]
    return any(re.search(p, t) for p in patterns)
