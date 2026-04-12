"""Medium task cases."""

from __future__ import annotations

from app.state import CaseGroundTruth, LoadedCase
from app.utils import case_list_path, load_json_cases

_CASE_FILE = case_list_path("medium.json")


def _to_loaded(raw: dict) -> LoadedCase:
    gt = raw["ground_truth"]
    return LoadedCase(
        case_id=raw["case_id"],
        task_name=raw["task_name"],
        symptoms=raw["symptoms"],
        vitals=dict(raw["vitals"]),
        age=int(raw["age"]),
        history=raw["history"],
        duration=raw["duration"],
        reported_red_flags=list(raw.get("reported_red_flags", [])),
        ground_truth=CaseGroundTruth(
            urgency=gt["urgency"],
            disposition=gt["disposition"],
            acceptable_dispositions=list(gt["acceptable_dispositions"]),
            reasoning_markers=list(gt["reasoning_markers"]),
            hidden_risk_flags=list(gt.get("hidden_risk_flags", [])),
        ),
    )


def load_medium_cases() -> list[LoadedCase]:
    return [_to_loaded(x) for x in load_json_cases(_CASE_FILE)]
