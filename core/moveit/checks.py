"""One line of a readiness checklist."""
from __future__ import annotations

from dataclasses import dataclass

OK, INFO, WARNING, ERROR = "ok", "info", "warning", "error"


@dataclass
class Check:
    level: str          # "ok", "info", "warning" or "error"
    title: str          # short, one line
    detail: str = ""    # what to do about it, in plain words


def has_errors(checks: list[Check]) -> bool:
    return any(c.level == ERROR for c in checks)


def summary(checks: list[Check]) -> str:
    errors = sum(c.level == ERROR for c in checks)
    warnings = sum(c.level == WARNING for c in checks)
    if errors:
        return f"{errors} problem(s) must be fixed first"
    if warnings:
        return f"Ready, with {warnings} warning(s)"
    return "Ready"
