
import json
from datetime import datetime, timezone, timedelta

import pytest

from src.observability import run_logger


@pytest.fixture
def setup_logger(monkeypatch, tmp_path):
    runs_dir = tmp_path / "pipeline_runs"
    monkeypatch.setattr(run_logger, "RUNS_DIR", runs_dir)
    return runs_dir


def test_create_run_record_creates_initial_record(setup_logger):
    path = run_logger.create_run_record(
        run_id="test_run_001",
        dag_id="incendios_misiones_etl",
    )

    assert path.exists()

    record = run_logger.get_run_record("test_run_001")

    assert record["schema_version"] == 1
    assert record["execution"]["status"] == "running"
    assert record["execution"]["dag_id"] == "incendios_misiones_etl"
    assert record["execution"]["finished_at"] is None

    for stage in run_logger.STAGES:
        assert record["stages"][stage]["status"] == "pending"
        assert record["stages"][stage]["metrics"] == {}


def test_create_run_record_is_idempotent(setup_logger):
    first_path = run_logger.create_run_record(
        "test_run_002",
        "test_dag",
    )

    run_logger.update_stage(
        "test_run_002",
        "ingestion",
        "success",
        {"records": 10},
    )

    second_path = run_logger.create_run_record(
        "test_run_002",
        "another_dag",
    )

    record = run_logger.get_run_record("test_run_002")

    assert first_path == second_path
    assert record["execution"]["dag_id"] == "test_dag"
    assert record["stages"]["ingestion"]["status"] == "success"
    assert record["stages"]["ingestion"]["metrics"]["records"] == 10


@pytest.mark.parametrize("run_id", ["", "   ", None, 123])
def test_get_run_record_path_rejects_invalid_run_id(setup_logger, run_id):
    with pytest.raises(ValueError):
        run_logger.get_run_record_path(run_id)


def test_safe_filename_prevents_collisions(setup_logger):
    first = run_logger.get_run_record_path("run/one")
    second = run_logger.get_run_record_path("run?one")

    assert first != second
    assert first.parent == second.parent


def test_normalize_datetime_accepts_supported_values():
    moment = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)

    assert run_logger._normalize_datetime(moment) == moment.isoformat()
    assert run_logger._normalize_datetime("2026-11-30T12:00:00") == "2026-11-30T12:00:00"
    assert isinstance(run_logger._normalize_datetime(None), str)


def test_normalize_datetime_rejects_invalid_type():
    with pytest.raises(TypeError, match="La fecha debe ser"):
        run_logger._normalize_datetime(123)


def test_update_stage_updates_status_and_merges_metrics(setup_logger):
    run_logger.create_run_record("test_run_003", "test_dag")

    run_logger.update_stage(
        "test_run_003",
        "ingestion",
        "running",
        {"records_downloaded": 10},
    )

    run_logger.update_stage(
        "test_run_003",
        "ingestion",
        "success",
        {"files_downloaded": 3},
    )

    record = run_logger.get_run_record("test_run_003")
    stage = record["stages"]["ingestion"]

    assert stage["status"] == "success"
    assert stage["metrics"]["records_downloaded"] == 10
    assert stage["metrics"]["files_downloaded"] == 3
    assert "updated_at" in stage


def test_update_stage_rejects_unknown_stage(setup_logger):
    run_logger.create_run_record("test_run_004", "test_dag")

    with pytest.raises(ValueError, match="Etapa desconocida"):
        run_logger.update_stage(
            "test_run_004",
            "unknown_stage",
            "success",
        )


def test_update_stage_rejects_unknown_status(setup_logger):
    run_logger.create_run_record("test_run_005", "test_dag")

    with pytest.raises(ValueError, match="Estado desconocido"):
        run_logger.update_stage(
            "test_run_005",
            "ingestion",
            "completed",
        )


def test_update_stage_rejects_invalid_metrics(setup_logger):
    run_logger.create_run_record("test_run_006", "test_dag")

    with pytest.raises(TypeError, match="metrics debe ser"):
        run_logger.update_stage(
            "test_run_006",
            "ingestion",
            "success",
            ["invalid"],
        )


def test_read_missing_record_raises_error(setup_logger):
    with pytest.raises(FileNotFoundError):
        run_logger.get_run_record("missing_run")


def test_finalize_run_calculates_duration(setup_logger):
    started = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    finished = started + timedelta(seconds=15.678)

    run_logger.create_run_record(
        "test_run_007",
        "test_dag",
        started_at=started,
    )

    path = run_logger.finalize_run(
        "test_run_007",
        status="success",
        finished_at=finished,
    )

    record = run_logger.get_run_record("test_run_007")

    assert path.exists()
    assert record["execution"]["status"] == "success"
    assert record["execution"]["duration_seconds"] == 15.678
    assert record["execution"]["failed_stage"] is None
    assert record["execution"]["error"] is None


def test_finalize_run_redacts_firms_api_key(setup_logger, monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "secret-test-key")

    run_logger.create_run_record("test_run_008", "test_dag")

    run_logger.finalize_run(
        "test_run_008",
        status="failed",
        failed_stage="ingestion",
        error="Request failed with key secret-test-key",
    )

    record = run_logger.get_run_record("test_run_008")

    assert "secret-test-key" not in record["execution"]["error"]
    assert "[REDACTED]" in record["execution"]["error"]


def test_finalize_run_truncates_long_errors(setup_logger):
    run_logger.create_run_record("test_run_009", "test_dag")

    run_logger.finalize_run(
        "test_run_009",
        status="failed",
        error="x" * 3000,
    )

    record = run_logger.get_run_record("test_run_009")

    assert len(record["execution"]["error"]) == 2000


def test_finalize_run_rejects_invalid_status(setup_logger):
    run_logger.create_run_record("test_run_010", "test_dag")

    with pytest.raises(ValueError, match="estado final"):
        run_logger.finalize_run(
            "test_run_010",
            status="running",
        )


def test_finalize_run_rejects_unknown_failed_stage(setup_logger):
    run_logger.create_run_record("test_run_011", "test_dag")

    with pytest.raises(ValueError, match="Etapa de fallo desconocida"):
        run_logger.finalize_run(
            "test_run_011",
            status="failed",
            failed_stage="unknown",
        )


def test_finalize_run_terminal_status_is_immutable(setup_logger):
    run_logger.create_run_record("test_run_012", "test_dag")

    run_logger.finalize_run(
        "test_run_012",
        status="success",
    )

    # Repetir el mismo resultado es idempotente.
    run_logger.finalize_run(
        "test_run_012",
        status="success",
    )

    with pytest.raises(RuntimeError, match="ya está finalizada"):
        run_logger.finalize_run(
            "test_run_012",
            status="failed",
        )

    record = run_logger.get_run_record("test_run_012")
    assert record["execution"]["status"] == "success"


def test_finalize_run_does_not_produce_negative_duration(setup_logger):
    started = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    finished = started - timedelta(seconds=5)

    run_logger.create_run_record(
        "test_run_013",
        "test_dag",
        started_at=started,
    )

    run_logger.finalize_run(
        "test_run_013",
        status="success",
        finished_at=finished,
    )

    record = run_logger.get_run_record("test_run_013")

    assert record["execution"]["duration_seconds"] == 0
