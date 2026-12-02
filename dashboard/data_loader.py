
from pathlib import Path

import polars as pl
import streamlit as st


# Raíz del proyecto: incendios-misiones/
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Archivos generados por las etapas de curación y análisis.
DATASETS = {
    "detections": {
        "path": "data/curated/detecciones/detecciones.parquet",
        "columns": [
            "detection_id",
            "latitude",
            "longitude",
            "acquisition_date",
            "source",
            "frp",
        ],
    },
    "daily_summary": {
        "path": "data/curated/resumen_diario/resumen_diario.parquet",
        "columns": [
            "date",
            "total_detections",
            "average_frp",
            "max_frp",
        ],
    },
    "sensor_summary": {
        "path": "data/gold/sensor_analysis/sensor_summary.parquet",
        "columns": [
            "source",
            "detection_count",
            "active_days",
            "frp_mean",
            "frp_median",
            "frp_max",
        ],
    },
    "daily_sensor_metrics": {
        "path": "data/gold/sensor_analysis/daily_sensor_metrics.parquet",
        "columns": [
            "acquisition_date",
            "source",
            "detection_count",
            "frp_mean",
        ],
    },
    "platform_summary": {
        "path": "data/gold/sensor_analysis/platform_summary.parquet",
        "columns": [
            "instrument",
            "satellite",
            "detection_count",
            "active_days",
        ],
    },
    "detection_anomalies": {
        "path": "data/gold/thermal_anomalies/detection_anomalies.parquet",
        "columns": [
            "detection_id",
            "acquisition_date",
            "source",
            "frp",
            "frp_iqr_limit",
            "is_frp_anomaly",
        ],
    },
    "daily_anomalies": {
        "path": "data/gold/thermal_anomalies/daily_anomalies.parquet",
        "columns": [
            "acquisition_date",
            "detection_count",
            "frp_total",
            "is_count_anomaly",
            "is_frp_anomaly",
        ],
    },
}


class DashboardDataError(Exception):
    """Error relacionado con los datos requeridos por el dashboard."""


def get_dataset_path(dataset_name: str) -> Path:
    """Devuelve la ruta absoluta de un dataset configurado."""

    if dataset_name not in DATASETS:
        raise DashboardDataError(
            f"Dataset no reconocido: {dataset_name}"
        )

    relative_path = DATASETS[dataset_name]["path"]
    return PROJECT_ROOT / relative_path


@st.cache_data(ttl=60, show_spinner=False)
def _read_parquet(path: str, modified_ns: int) -> pl.DataFrame:
    """
    Lee un Parquet y conserva el resultado en caché.

    modified_ns permite invalidar la caché cuando el archivo
    cambia después de una ejecución del pipeline.
    """
    return pl.read_parquet(path)


def load_dataset(dataset_name: str) -> pl.DataFrame:
    """Valida y carga un dataset individual."""

    path = get_dataset_path(dataset_name)

    if not path.is_file():
        raise DashboardDataError(
            f"No se encontró el archivo requerido: {path}"
        )

    modified_ns = path.stat().st_mtime_ns
    dataframe = _read_parquet(str(path), modified_ns)

    required_columns = set(
        DATASETS[dataset_name]["columns"]
    )
    available_columns = set(dataframe.columns)
    missing_columns = required_columns - available_columns

    if missing_columns:
        raise DashboardDataError(
            f"El archivo {path.name} no contiene las columnas: "
            f"{', '.join(sorted(missing_columns))}"
        )

    return dataframe


def load_dashboard_data() -> dict[str, pl.DataFrame]:
    """Carga todos los datasets necesarios para el dashboard."""

    return {
        name: load_dataset(name)
        for name in DATASETS
    }
