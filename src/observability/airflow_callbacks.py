from src.observability.run_logger import (
    create_run_record,
    update_stage,
    finalize_run,
    get_run_record,
    get_run_record_path,
)


TASK_STAGE_MAP = {
    "download_firms": "ingestion",
    "process_misiones": "processing",
    "validate_quality": "quality",
    "build_curated_detections": "curation",
    "build_daily_summary": "daily_summary",
    "build_thermal_anomalies": "thermal_anomalies",
    "build_sensor_temporal_analysis": "sensor_analysis",
}


def record_task_failure(context: dict) -> None:
    """
    Registra el fallo definitivo de una tarea de Airflow.

    Airflow ejecuta este callback cuando la tarea falla
    definitivamente, después de agotar sus reintentos.
    """

    run_id = context["run_id"]
    dag_id = context["dag"].dag_id
    task_id = context["task"].task_id
    exception = context.get("exception")

    dag_run = context.get("dag_run")
    started_at = getattr(dag_run, "start_date", None)

    # Crear el registro si falló incluso la inicialización.
    if not get_run_record_path(run_id).exists():
        create_run_record(
            run_id=run_id,
            dag_id=dag_id,
            started_at=started_at,
        )

    record = get_run_record(run_id)

    # No sobrescribir un fallo que ya fue registrado.
    if record["execution"]["status"] == "failed":
        return

    failed_stage = TASK_STAGE_MAP.get(task_id)

    if failed_stage:
        update_stage(
            run_id=run_id,
            stage=failed_stage,
            status="failed",
        )

    if exception is not None:
        error = f"{type(exception).__name__}: {exception}"
    else:
        error = f"La tarea {task_id} falló."

    finalize_run(
        run_id=run_id,
        status="failed",
        failed_stage=failed_stage,
        error=error,
    )

    print(
        f"Fallo registrado: run_id={run_id}, "
        f"task_id={task_id}, stage={failed_stage}"
    )
