import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUNS_DIR = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "pipeline_runs"
)

STAGES = (
    "ingestion",
    "processing",
    "quality",
    "curation",
    "daily_summary",
    "thermal_anomalies",
    "sensor_analysis",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_datetime(value) -> str:
    if value is None:
        return _utc_now()

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, str):
        return value

    raise TypeError("La fecha debe ser datetime, string o None.")


def _safe_filename(run_id: str) -> str:
    normalized = re.sub(
        r"[^a-zA-Z0-9_.-]+",
        "_",
        run_id,
    ).strip("._")

    if not normalized:
        normalized = "run"

    # El hash evita colisiones entre IDs normalizados.
    suffix = hashlib.sha256(
        run_id.encode("utf-8")
    ).hexdigest()[:12]

    return f"{normalized[:100]}_{suffix}.json"


def get_run_record_path(run_id: str) -> Path:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id debe ser un string no vacío.")

    return RUNS_DIR / _safe_filename(run_id)


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(
        f".{path.name}.tmp"
    )

    try:
        temporary_path.write_text(
            json.dumps(
                record,
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

        temporary_path.replace(path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _read_record(run_id: str) -> dict:
    path = get_run_record_path(run_id)

    if not path.exists():
        raise FileNotFoundError(
            f"No existe el registro de ejecución: {run_id}"
        )

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def create_run_record(
    run_id: str,
    dag_id: str,
    started_at=None,
) -> Path:
    """
    Crea el registro inicial de una ejecución.

    Es idempotente: si el archivo ya existe, no lo reinicia.
    Esto permite utilizarlo con tareas que tienen reintentos.
    """

    if not isinstance(dag_id, str) or not dag_id.strip():
        raise ValueError("dag_id debe ser un string no vacío.")

    path = get_run_record_path(run_id)

    if path.exists():
        return path

    record = {
        "schema_version": 1,
        "execution": {
            "run_id": run_id,
            "dag_id": dag_id,
            "status": "running",
            "started_at": _normalize_datetime(started_at),
            "finished_at": None,
            "duration_seconds": None,
            "failed_stage": None,
            "error": None,
        },
        "stages": {
            stage: {
                "status": "pending",
                "metrics": {},
            }
            for stage in STAGES
        },
    }

    _write_record(path, record)

    return path


def update_stage(
    run_id: str,
    stage: str,
    status: str,
    metrics: dict | None = None,
) -> Path:
    """
    Actualiza el estado y las métricas de una etapa.
    """

    if stage not in STAGES:
        raise ValueError(f"Etapa desconocida: {stage}")

    allowed_statuses = {
        "pending",
        "running",
        "success",
        "failed",
        "skipped",
    }

    if status not in allowed_statuses:
        raise ValueError(f"Estado desconocido: {status}")

    if metrics is not None and not isinstance(metrics, dict):
        raise TypeError("metrics debe ser un diccionario.")

    record = _read_record(run_id)

    record["stages"][stage]["status"] = status
    record["stages"][stage]["updated_at"] = _utc_now()

    if metrics is not None:
        record["stages"][stage]["metrics"].update(metrics)

    path = get_run_record_path(run_id)
    _write_record(path, record)

    return path


def _redact_error(error: str | None) -> str | None:
    if error is None:
        return None

    result = str(error)

    # Evitar guardar accidentalmente la clave de FIRMS.
    secret = os.getenv("FIRMS_MAP_KEY")

    if secret:
        result = result.replace(secret, "[REDACTED]")

    return result[:2000]


def finalize_run(
    run_id: str,
    status: str,
    failed_stage: str | None = None,
    error: str | None = None,
    finished_at=None,
) -> Path:
    """
    Finaliza una ejecución y calcula su duración.

    Los estados terminales son inmutables:
    una ejecución finalizada no puede cambiar de resultado.
    """

    if status not in {"success", "failed"}:
        raise ValueError(
            "El estado final debe ser 'success' o 'failed'."
        )

    if failed_stage is not None and failed_stage not in STAGES:
        raise ValueError(
            f"Etapa de fallo desconocida: {failed_stage}"
        )

    record = _read_record(run_id)
    path = get_run_record_path(run_id)

    current_status = record["execution"]["status"]

    # Proteger los estados terminales.
    if current_status in {"success", "failed"}:

        if current_status == status:
            return path

        raise RuntimeError(
            f"La ejecución '{run_id}' ya está finalizada "
            f"con estado '{current_status}' y no puede "
            f"cambiar a '{status}'."
        )

    finished = _normalize_datetime(finished_at)

    started = datetime.fromisoformat(
        record["execution"]["started_at"]
    )

    finished_datetime = datetime.fromisoformat(finished)

    duration = (
        finished_datetime - started
    ).total_seconds()

    record["execution"].update({
        "status": status,
        "finished_at": finished,
        "duration_seconds": max(0, round(duration, 3)),
        "failed_stage": failed_stage,
        "error": _redact_error(error),
    })

    _write_record(path, record)

    return path


def get_run_record(run_id: str) -> dict:
    """Devuelve el contenido de un registro de ejecución."""

    return _read_record(run_id)
