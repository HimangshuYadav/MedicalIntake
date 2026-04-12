"""Task loaders and grading."""

from app.tasks.easy import load_easy_cases
from app.tasks.hard import load_hard_cases
from app.tasks.medium import load_medium_cases

__all__ = ["load_easy_cases", "load_medium_cases", "load_hard_cases"]
