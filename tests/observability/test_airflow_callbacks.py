
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from src.observability import run_logger
from src.observability.airflow_callbacks import record_task_failure


@pytest.fixture
def setup_callback(monkeypatch, tmp_path):
    runs_dir = tmp_path / "pipeline_runs"
    monkeypatch.setattr(run_logger, "RUNS_DIR", runs_dir)
    return runs_dir


def make_context(
    run_id="callback_test_001",
    task_id="download_firms",
    exception=None,
):
    return {
        "run_id": run_id,
        "dag": SimpleNamespace(dag_id="incendios_misiones_etl"),
        "task": SimpleNamespace(task_id=task_id),
        "exception": exception,
        "dag_run": SimpleNamespace(
            start_date=datetime(
                2026, 11, 30, 10, 0,
                tzinfo=timezone.utc,
            )
        ),
    }


@pytest.mark.parametrize(
    ("task_id", "expected_stage"),
    [
        ("download_firms", "ingestion"),
        ("process_misiones", "processing"),
        ("validate_quality", "quality"),
        ("build_curated_detections", "curation"),
        ("build_daily_summary", "daily_summary"),
        ("build_thermal_anomalies", "thermal_anomalies"),
    ],
)
def test_callback_maps_task_to_stage(
    setup_callback,
    task_id,
    expected_stage,
):
    run_id = f"callback_{task_id}"

    run_logger.create_run_record(
        run_id,
        "incendios_misiones_etl",
    )

    context = make_context(
        run_id=run_id,
        task_id=task_id,
        exception=RuntimeError("Test failure"),
    )

    record_task_failure(context)

    record = run_logger.get_run_record(run_id)

    assert record["execution"]["status"] == "failed"
    assert record["execution"]["failed_stage"] == expected_stage
    assert record["stages"][expected_stage]["status"] == "failed"


def test_callback_creates_record_if_missing(setup_callback):
    context = make_context(
        run_id="callback_without_initial_record",
        task_id="download_firms",
        exception=TimeoutError("Connection timeout"),
    )

    record_task_failure(context)

    record = run_logger.get_run_record(
        "callback_without_initial_record"
    )

    assert record["execution"]["status"] == "failed"
    assert record["execution"]["dag_id"] == "incendios_misiones_etl"
    assert record["execution"]["failed_stage"] == "ingestion"
    assert "TimeoutError" in record["execution"]["error"]


def test_callback_handles_task_without_exception(setup_callback):
    run_id = "callback_without_exception"

    run_logger.create_run_record(
        run_id,
        "incendios_misiones_etl",
    )

    context = make_context(
        run_id=run_id,
        task_id="download_firms",
        exception=None,
    )

    record_task_failure(context)

    record = run_logger.get_run_record(run_id)

    assert record["execution"]["status"] == "failed"
    assert record["execution"]["error"] == "La tarea download_firms falló."


def test_callback_handles_unknown_task(setup_callback):
    run_id = "callback_unknown_task"

    run_logger.create_run_record(
        run_id,
        "incendios_misiones_etl",
    )

    context = make_context(
        run_id=run_id,
        task_id="unknown_task",
        exception=RuntimeError("Unknown task failure"),
    )

    record_task_failure(context)

    record = run_logger.get_run_record(run_id)

    assert record["execution"]["status"] == "failed"
    assert record["execution"]["failed_stage"] is None
    assert "RuntimeError" in record["execution"]["error"]


def test_callback_does_not_overwrite_existing_failure(setup_callback):
    run_id = "callback_existing_failure"

    run_logger.create_run_record(
        run_id,
        "incendios_misiones_etl",
    )

    run_logger.finalize_run(
        run_id,
        status="failed",
        failed_stage="processing",
        error="Original failure",
    )

    context = make_context(
        run_id=run_id,
        task_id="download_firms",
        exception=RuntimeError("Different failure"),
    )

    record_task_failure(context)

    record = run_logger.get_run_record(run_id)

    assert record["execution"]["failed_stage"] == "processing"
    assert record["execution"]["error"] == "Original failure"
