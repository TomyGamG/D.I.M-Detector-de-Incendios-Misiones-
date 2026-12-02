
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
    / "thermal_anomalies"
)

MIN_IQR_OBSERVATIONS = 5

def calculate_iqr_limit(values: pl.Series) -> float | None:
    """
    Calcula el límite superior IQR.

    Requiere al menos MIN_IQR_OBSERVATIONS valores validos.
    """
    valid_values = values.drop_nulls()

    if valid_values.len() < MIN_IQR_OBSERVATIONS:
        return None

    q1 = valid_values.quantile(0.25)
    q3 = valid_values.quantile(0.75)

    if q1 is None or q3 is None:
        return None

    return float(q3 + 1.5 * (q3 - q1))


def build_detection_anomalies(
    input_file: Path | None = None,
    output_file: Path | None = None,
) -> Path:
    """
    Identifica detecciones térmicas potencialmente atípicas.

    Los límites IQR se calculan independientemente para cada source.
    Conserva todas las detecciones.
    """
    input_file = Path(input_file or DEFAULT_INPUT_FILE)

    output_file = Path(
        output_file
        or DEFAULT_OUTPUT_DIR / "detection_anomalies.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de entrada: {input_file}"
        )

    detections = pl.read_parquet(input_file)

    if detections.is_empty():
        raise RuntimeError("El archivo de detecciones está vacío.")

    required_columns = {"source", "frp"}

    missing_columns = required_columns - set(detections.columns)

    if missing_columns:
        raise ValueError(
            f"Faltan columnas requeridas: {sorted(missing_columns)}"
        )

    limits = []

    for source in detections["source"].drop_nulls().unique().sort():
        source_values = detections.filter(
            pl.col("source") == source
        )["frp"]

        limit = calculate_iqr_limit(source_values)

        limits.append({
            "source": source,
            "frp_iqr_limit": limit,
        })

    limits_df = pl.DataFrame(
        limits,
        schema={
            "source": pl.String,
            "frp_iqr_limit": pl.Float64,
        },
    )

    result = (
        detections
        .join(limits_df, on="source", how="left")
        .with_columns(
            (
                pl.col("frp").is_not_null()
                & pl.col("frp_iqr_limit").is_not_null()
                & (pl.col("frp") > pl.col("frp_iqr_limit"))
            ).alias("is_frp_anomaly")
        )
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    result.write_parquet(
        output_file,
        compression="zstd",
    )

    return output_file


def build_daily_anomalies(
    input_file: Path | None = None,
    output_file: Path | None = None,
) -> Path:
    """
    Identifica jornadas potencialmente atípicas según cantidad
    de detecciones y FRP acumulada.
    """
    input_file = Path(input_file or DEFAULT_INPUT_FILE)

    output_file = Path(
        output_file
        or DEFAULT_OUTPUT_DIR / "daily_anomalies.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de entrada: {input_file}"
        )

    detections = pl.read_parquet(input_file)

    if detections.is_empty():
        raise RuntimeError("El archivo de detecciones está vacío.")

    required_columns = {"acquisition_date", "frp"}

    missing_columns = required_columns - set(detections.columns)

    if missing_columns:
        raise ValueError(
            f"Faltan columnas requeridas: {sorted(missing_columns)}"
        )

    daily = (
        detections
        .group_by("acquisition_date")
        .agg(
            pl.len().alias("detection_count"),
            pl.when(pl.col("frp").count() > 0).then(pl.col("frp").sum()).otherwise(None).alias("frp_total"),
        )
        .sort("acquisition_date")
    )

    count_limit = calculate_iqr_limit(
        daily["detection_count"]
    )

    frp_limit = calculate_iqr_limit(
        daily["frp_total"]
    )

    daily = daily.with_columns(
        pl.lit(count_limit, dtype=pl.Float64).alias(
            "detection_count_iqr_limit"
        ),
        pl.lit(frp_limit, dtype=pl.Float64).alias(
            "frp_total_iqr_limit"
        ),
    )

    daily = daily.with_columns(
        (
            pl.col("detection_count_iqr_limit").is_not_null()
            & (
                pl.col("detection_count")
                > pl.col("detection_count_iqr_limit")
            )
        ).alias("is_count_anomaly"),
        (
            pl.col("frp_total").is_not_null()
            & pl.col("frp_total_iqr_limit").is_not_null()
            & (
                pl.col("frp_total")
                > pl.col("frp_total_iqr_limit")
            )
        ).alias("is_frp_anomaly"),
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    daily.write_parquet(
        output_file,
        compression="zstd",
    )

    return output_file


def build_thermal_anomalies(
    input_file: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """
    Construye ambos conjuntos de resultados analíticos.
    """
    input_file = Path(input_file or DEFAULT_INPUT_FILE)
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)

    detection_output = output_dir / "detection_anomalies.parquet"
    daily_output = output_dir / "daily_anomalies.parquet"

    build_detection_anomalies(
        input_file,
        detection_output,
    )

    build_daily_anomalies(
        input_file,
        daily_output,
    )

    return detection_output, daily_output
