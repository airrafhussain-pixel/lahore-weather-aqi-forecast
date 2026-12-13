"""Tests validating GitHub Actions CI/CD workflow schedules, drift dispatch, concurrency, & security."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _load_workflow(filename: str) -> tuple[str, dict[str, Any]]:
    path = WORKFLOWS_DIR / filename
    assert path.exists(), f"Missing workflow file: {path}"
    raw = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return raw, parsed


def test_all_workflows_valid_yaml_python_311_and_cpu_pytorch() -> None:
    expected_files = (
        "ci_tests.yml",
        "hourly_forecast.yml",
        "daily_and_drift_training.yml",
    )
    for fname in expected_files:
        raw, doc = _load_workflow(fname)
        assert "jobs" in doc and doc["jobs"]
        assert 'python-version: "3.11"' in raw
        assert "https://download.pytorch.org/whl/cpu" in raw


def test_hourly_forecast_workflow_schedule_and_entrypoint() -> None:
    raw, doc = _load_workflow("hourly_forecast.yml")
    triggers = doc["on"]
    crons = [entry["cron"] for entry in triggers["schedule"]]
    # Hourly cron: minute field followed by `* * * *`
    assert any(re.match(r"^\d+\s+\*\s+\*\s+\*\s+\*$", c) for c in crons)
    assert "workflow_dispatch" in triggers
    assert "python -m src.pipelines.hourly_agent_pipeline" in raw


def test_daily_and_drift_training_workflow_triggers_and_entrypoints() -> None:
    raw, doc = _load_workflow("daily_and_drift_training.yml")
    triggers = doc["on"]
    crons = [entry["cron"] for entry in triggers["schedule"]]
    # Daily cron: `<min> <hour> * * *`
    assert any(re.match(r"^\d+\s+\d+\s+\*\s+\*\s+\*$", c) for c in crons)

    # Exact match with `dispatch_github_retraining_workflow` (`event_type="drift-retrain"`).
    assert triggers["repository_dispatch"]["types"] == ["drift-retrain"]
    assert "workflow_dispatch" in triggers
    assert "python -m src.pipelines.training_pipeline" in raw
    assert "python -m src.pipelines.hourly_agent_pipeline --daily-report" in raw


def test_workflows_concurrency_no_main_branch_and_no_hardcoded_secrets() -> None:
    # Stateful Hopsworks pipelines must queue rather than canceling or racing overlapping runs (Rule 5).
    for stateful in ("hourly_forecast.yml", "daily_and_drift_training.yml"):
        _, doc = _load_workflow(stateful)
        assert doc["concurrency"]["cancel-in-progress"] is False

    # Rule 2: Never target `main` branch in CI triggers.
    _, ci_doc = _load_workflow("ci_tests.yml")
    push_branches = ci_doc["on"]["push"]["branches"]
    pr_branches = ci_doc["on"]["pull_request"]["branches"]
    assert "develop" in push_branches
    assert "develop" in pr_branches
    assert "main" not in push_branches
    assert "main" not in pr_branches

    # Rule 3: No literal token prefixes or hardcoded keys in any workflow YAML.
    secret_prefix_re = re.compile(
        r"(?:ghp_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|gsk_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9]{16,})"
    )
    for yml_path in WORKFLOWS_DIR.glob("*.yml"):
        txt = yml_path.read_text(encoding="utf-8")
        assert secret_prefix_re.search(txt) is None, f"Secret pattern found in {yml_path}"
