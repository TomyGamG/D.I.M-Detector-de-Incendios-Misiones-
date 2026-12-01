
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import (
    dag,
    task,
    get_current_context,
)
from airflow.task.trigger_rule import TriggerRule


# Incorporar la raíz del proyecto al path de Python.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# Importar las funciones del proyecto.
from src.ingestion.firms_client import download_latest
from src.processing.filter_misiones import process_files
from src.processing.quality_checks import check_quality
from src.curation.build_detections import build_detections
from src.curation.build_daily_summary import (
    build_daily_summary as build_daily_summary_table
)
from src.observability.airflow_callbacks import record_task_failure
from src.observability.run_logger import (
    create_run_record,
    update_stage,
    finalize_run,
    get_run_record_path,
    get_run_record,
)


def get_current_run_id() -> str:
    """Obtiene el identificador de la ejecución actual."""

    context = get_current_context()
    return context["dag_run"].run_id


def update_current_stage(
    stage: str,
    status: str,
    metrics: dict | None = None,
) -> None:
    """Actualiza una etapa de la ejecución actual."""

    update_stage(
        run_id=get_current_run_id(),
        stage=stage,
        status=status,
        metrics=metrics,
    )


def relative_project_path(path: Path) -> str:
    """Convierte una ruta a formato relativo al proyecto."""

    return Path(path).resolve().relative_to(
        PROJECT_ROOT.resolve()
    ).as_posix()


@dag(
    dag_id="incendios_misiones_etl",
    description="Pipeline ETL de detecciones satelitales de incendios en Misiones",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
        "on_failure_callback": record_task_failure,
    },
    tags=["incendios", "misiones", "NASA", "ETL"],
)
def incendios_misiones_etl():

    @task
    def start_pipeline() -> str:
        """Crea el registro de trazabilidad de la ejecución."""

        context = get_current_context()
        dag_run = context["dag_run"]

        path = create_run_record(
            run_id=dag_run.run_id,
            dag_id=dag_run.dag_id,
            started_at=dag_run.start_date,
        )

        print(f"Registro de ejecución: {path}")

        return str(path)

    @task
    def download_firms() -> dict:
        """Descarga las tres fuentes de NASA FIRMS."""

        update_current_stage("ingestion", "running")

        try:
            result = download_latest()

            metrics = {
                "files": result["files"],
                "sources": result["sources"],
                "total_records": result["total_records"],
            }

            update_current_stage(
                "ingestion",
                "success",
                metrics,
            )

            return result

        except Exception:
            update_current_stage("ingestion", "failed")
            raise

    @task
    def process_misiones(download_result: dict) -> str:
        """Filtra los CSV recibidos usando el límite provincial."""

        update_current_stage("processing", "running")

        try:
            paths = [
                PROJECT_ROOT / Path(file)
                for file in download_result["files"]
            ]

            output = process_files(paths)

            metrics = {
                "input_files": download_result["files"],
                "output_file": relative_project_path(output),
            }

            update_current_stage(
                "processing",
                "success",
                metrics,
            )

            return str(output)

        except Exception:
            update_current_stage("processing", "failed")
            raise

    @task
    def validate_quality(input_file: str) -> dict:
        """Ejecuta los controles de calidad."""

        update_current_stage("quality", "running")

        try:
            result = check_quality(Path(input_file))

            metrics = {
                "status": result["status"],
                "records_analyzed": result["records_analyzed"],
                "errors": result["errors"],
                "warnings": result["warnings"],
            }

            update_current_stage(
                "quality",
                "success",
                metrics,
            )

            return result

        except Exception:
            update_current_stage("quality", "failed")
            raise

    @task
    def build_curated_detections(
        input_file: str,
        quality_result: dict,
    ) -> str:
        """Construye la tabla CURATED de detecciones."""

        update_current_stage("curation", "running")

        try:
            if quality_result["status"] != "approved":
                raise RuntimeError(
                    "La validación de calidad no fue aprobada."
                )

            output = build_detections(
                input_file=Path(input_file),
                incremental=True,
            )

            metrics = {
                "output_file": relative_project_path(output),
                "incremental": True,
            }

            update_current_stage(
                "curation",
                "success",
                metrics,
            )

            return str(output)

        except Exception:
            update_current_stage("curation", "failed")
            raise

    @task
    def build_daily_summary(input_file: str) -> str:
        """Genera el resumen diario con DuckDB."""

        update_current_stage("daily_summary", "running")

        try:
            output = build_daily_summary_table(
                input_file=Path(input_file)
            )

            metrics = {
                "output_file": relative_project_path(output),
            }

            update_current_stage(
                "daily_summary",
                "success",
                metrics,
            )

            return str(output)

        except Exception:
            update_current_stage("daily_summary", "failed")
            raise

    @task(trigger_rule=TriggerRule.ALL_DONE)
    def finalize_pipeline() -> None:
        """Finaliza el registro verificando los estados reales de Airflow."""

        context = get_current_context()
        dag_run = context["dag_run"]

        run_id = dag_run.run_id

        # Crear el registro si falló la inicialización.
        if not get_run_record_path(run_id).exists():
            create_run_record(
                run_id=run_id,
                dag_id=dag_run.dag_id,
                started_at=dag_run.start_date,
            )

        # Consultar los estados de las tareas de esta ejecución.
        ti = context["ti"]

        all_states = ti.get_task_states(
            dag_id=dag_run.dag_id,
            run_ids=[run_id],
        )

        if all_states is None:
            raise RuntimeError(
                "Airflow no devolvio los estados de las tareas."
            )

        task_states = all_states.get(run_id, {})

        stage_by_task = {
            "download_firms": "ingestion",
            "process_misiones": "processing",
            "validate_quality": "quality",
            "build_curated_detections": "curation",
            "build_daily_summary": "daily_summary",
        }

        ordered_task_ids = [
            "start_pipeline",
            "download_firms",
            "process_misiones",
            "validate_quality",
            "build_curated_detections",
            "build_daily_summary",
        ]

        # Ninguna tarea esperada puede faltar o quedar sin éxito.
        problems = [
            (task_id, task_states.get(task_id, "missing"))
            for task_id in ordered_task_ids
            if task_states.get(task_id) != "success"
        ]

        record = get_run_record(run_id)

        # Comprobar si el callback ya registró un fallo.
        already_failed = (
            record["execution"]["status"] == "failed"
        )

        if problems or already_failed:

            if problems:
                first_task, first_state = problems[0]

                failed_stage = stage_by_task.get(first_task)

                error = (
                    f"La tarea '{first_task}' terminó "
                    f"con estado '{first_state}'. "
                    "Consultar los logs de Airflow."
                )

                # Actualizar los estados de las etapas.
                for task_id, stage in stage_by_task.items():
                    state = task_states.get(task_id)

                    if state == "failed":
                        update_stage(run_id, stage, "failed")

                    elif state in {
                        "upstream_failed",
                        "skipped",
                        None,
                    }:
                        update_stage(run_id, stage, "skipped")

                if not already_failed:
                    finalize_run(
                        run_id=run_id,
                        status="failed",
                        failed_stage=failed_stage,
                        error=error,
                    )

            else:
                error = record["execution"]["error"] or (
                    "La ejecución fue marcada como fallida."
                )

            print(f"Pipeline fallido: {error}")

            # Propagar el fallo a Airflow.
            raise RuntimeError(error)

        # Solo se llega aquí si todas las tareas esperadas
        # terminaron correctamente.
        finalize_run(
            run_id=run_id,
            status="success",
        )

        print("Ejecución finalizada correctamente.")

    # Definición del flujo.
    initialized = start_pipeline()

    raw_files = download_firms()

    processed_file = process_misiones(raw_files)

    quality_result = validate_quality(processed_file)

    curated_file = build_curated_detections(
        processed_file,
        quality_result,
    )

    summary_file = build_daily_summary(curated_file)

    finalized = finalize_pipeline()

    # La tarea final espera a todas las etapas, incluso si alguna falla.
    initialized >> raw_files >> processed_file
    processed_file >> quality_result
    quality_result >> curated_file
    curated_file >> summary_file

    [
        initialized,
        raw_files,
        processed_file,
        quality_result,
        curated_file,
        summary_file,
    ] >> finalized


incendios_misiones_etl()
