from pathlib import Path

import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "curated"
    / "detecciones"
    / "detecciones.parquet"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "gold"
    / "sensor_analysis"
)

REQUIRED_COLUMNS = {
    "acquisition_date",
    "source",
    "instrument",
    "satellite",
    "frp",
}


def _load_detections(input_file: Path) -> pl.DataFrame:
    """Carga y valida las detecciones curadas."""

    if not input_file.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de entrada: {input_file}"
        )

    detections = pl.read_parquet(input_file)

    if detections.is_empty():
        raise RuntimeError("El archivo de detecciones está vacío.")

    missing_columns = REQUIRED_COLUMNS - set(detections.columns)

    if missing_columns:
        raise ValueError(
            f"Faltan columnas requeridas: {sorted(missing_columns)}"
        )

    grouping_columns = [
        "acquisition_date",
        "source",
        "instrument",
        "satellite",
    ]

    null_counts = detections.select(
        pl.col(column).null_count().alias(column)
        for column in grouping_columns
    ).row(0, named=True)

    invalid_columns = [
        column
        for column, count in null_counts.items()
        if count > 0
    ]

    if invalid_columns:
        raise ValueError(
            "Hay valores nulos en las columnas de identificación: "
            f"{invalid_columns}"
        )

    return detections


def build_sensor_summary(
    detections: pl.DataFrame,
    output_file: Path,
) -> Path:
    """Genera estadísticas históricas agrupadas por fuente."""

    result = (
        detections
        .group_by("source")
        .agg(
            pl.len().alias("detection_count"),
            pl.col("acquisition_date")
            .n_unique()
            .alias("active_days"),
            pl.col("acquisition_date")
            .min()
            .alias("first_date"),
            pl.col("acquisition_date")
            .max()
            .alias("last_date"),
            pl.col("frp")
            .count()
            .alias("frp_observations"),
            pl.col("frp")
            .mean()
            .alias("frp_mean"),
            pl.col("frp")
            .median()
            .alias("frp_median"),
            pl.col("frp")
            .max()
            .alias("frp_max"),
        )
        .sort("source")
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    result.write_parquet(
        output_file,
        compression="zstd",
    )

    return output_file


def build_daily_sensor_metrics(
    detections: pl.DataFrame,
    output_file: Path,
) -> Path:
    """Genera métricas temporales agrupadas por fecha y fuente."""

    result = (
        detections
        .group_by(["acquisition_date", "source"])
        .agg(
            pl.len().alias("detection_count"),
            pl.col("frp")
            .count()
            .alias("frp_observations"),
            pl.col("frp")
            .mean()
            .alias("frp_mean"),
            pl.col("frp")
            .median()
            .alias("frp_median"),
            pl.col("frp")
            .max()
            .alias("frp_max"),
        )
        .sort(["acquisition_date", "source"])
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    result.write_parquet(
        output_file,
        compression="zstd",
    )

    return output_file


def build_platform_summary(
    detections: pl.DataFrame,
    output_file: Path,
) -> Path:
    """Compara las plataformas por instrumento y satélite."""

    result = (
        detections
        .group_by(["instrument", "satellite"])
        .agg(
            pl.len().alias("detection_count"),
            pl.col("acquisition_date")
            .n_unique()
            .alias("active_days"),
            pl.col("frp")
            .count()
            .alias("frp_observations"),
            pl.col("frp")
            .mean()
            .alias("frp_mean"),
            pl.col("frp")
            .median()
            .alias("frp_median"),
            pl.col("frp")
            .max()
            .alias("frp_max"),
        )
        .sort(["instrument", "satellite"])
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    result.write_parquet(
        output_file,
        compression="zstd",
    )

    return output_file


def build_sensor_temporal_analysis(
    input_file: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Construye los tres conjuntos de análisis temporal y comparativo."""

    input_file = Path(input_file or DEFAULT_INPUT_FILE)
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)

    detections = _load_detections(input_file)

    summary_output = output_dir / "sensor_summary.parquet"
    daily_output = output_dir / "daily_sensor_metrics.parquet"
    platform_output = output_dir / "platform_summary.parquet"

    build_sensor_summary(
        detections,
        summary_output,
    )

    build_daily_sensor_metrics(
        detections,
        daily_output,
    )

    build_platform_summary(
        detections,
        platform_output,
    )

    return (
        summary_output,
        daily_output,
        platform_output,
    )
