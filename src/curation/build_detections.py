
import hashlib
import json
import math
from pathlib import Path

import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "detecciones_misiones.parquet"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "curated"
    / "detecciones"
    / "detecciones.parquet"
)


def generate_detection_id(row: dict) -> str:
    """Genera un identificador SHA-256 determinista."""

    latitude = float(row["latitude"])
    longitude = float(row["longitude"])

    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise ValueError("Coordenadas inválidas.")

    source = str(row["source"]).strip()
    satellite = str(row["satellite"]).strip()
    instrument = str(row["instrument"]).strip()

    if not source or not satellite or not instrument:
        raise ValueError("Faltan campos de identidad.")

    payload = {
        "schema": "firms-observation-v1",
        "source": source,
        "latitude": latitude.hex(),
        "longitude": longitude.hex(),
        "acquisition_date": row["acquisition_date"].isoformat(),
        "acq_time": int(row["acq_time"]),
        "satellite": satellite,
        "instrument": instrument,
    }

    canonical_data = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )

    return hashlib.sha256(
        canonical_data.encode("utf-8")
    ).hexdigest()


def validate_historical_ids(df: pl.DataFrame) -> None:
    """Comprueba que el histórico use IDs SHA-256 válidos."""

    if "detection_id" not in df.columns:
        raise RuntimeError(
            "El histórico no contiene detection_id."
        )

    ids = df["detection_id"].to_list()

    invalid = [
        value
        for value in ids
        if not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ]

    if invalid:
        raise RuntimeError(
            "El histórico contiene IDs incompatibles con SHA-256. "
            "Es necesario migrarlo antes de una carga incremental."
        )


def normalize_curated_types(df: pl.DataFrame) -> pl.DataFrame:
    """Normaliza las columnas numéricas de la tabla CURATED."""

    numeric_columns = [
        "frp",
        "brightness",
        "bright_t31",
        "bright_ti4",
        "bright_ti5",
        "scan",
        "track",
    ]

    expressions = [
        pl.col(column).cast(pl.Float64, strict=True)
        for column in numeric_columns
        if column in df.columns
    ]

    if expressions:
        df = df.with_columns(expressions)

    return df


def build_detections(
    input_file: Path | None = None,
    output_file: Path | None = None,
    incremental: bool = True,
) -> Path:
    """
    Construye la tabla CURATED de detecciones.

    incremental=True:
        Incorpora el lote al histórico existente.

    incremental=False:
        Construye una tabla nueva desde el lote recibido.
    """

    input_file = Path(input_file or DEFAULT_INPUT_FILE)
    output_file = Path(output_file or DEFAULT_OUTPUT_FILE)

    if not input_file.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {input_file}"
        )

    print("Construyendo tabla CURATED de detecciones...")
    print(f"Entrada: {input_file}")
    print(f"Modo incremental: {incremental}")

    df = pl.read_parquet(input_file)

    if df.is_empty():
        raise RuntimeError("No hay detecciones para procesar.")

    required_columns = {
        "latitude",
        "longitude",
        "acq_date",
        "acq_time",
        "satellite",
        "instrument",
        "source",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Faltan columnas obligatorias: {sorted(missing)}"
        )

    df = df.with_columns(
        pl.col("latitude").cast(pl.Float64),
        pl.col("longitude").cast(pl.Float64),
        pl.col("acq_date")
        .str.to_date(format="%Y-%m-%d", strict=True)
        .alias("acquisition_date"),
        pl.col("acq_time").cast(pl.Int64),
        pl.col("satellite").cast(pl.String),
        pl.col("instrument").cast(pl.String),
        pl.col("source").cast(pl.String),
    )

    identity_columns = [
        "source",
        "latitude",
        "longitude",
        "acquisition_date",
        "acq_time",
        "satellite",
        "instrument",
    ]

    detection_ids = [
        generate_detection_id(row)
        for row in df.select(identity_columns).iter_rows(named=True)
    ]

    df = df.with_columns(
        pl.Series(
            "detection_id",
            detection_ids,
            dtype=pl.String,
        )
    )

    preferred_columns = [
        "detection_id",
        "latitude",
        "longitude",
        "acquisition_date",
        "acq_time",
        "satellite",
        "instrument",
        "source",
        "confidence",
        "frp",
        "brightness",
        "bright_t31",
        "bright_ti4",
        "bright_ti5",
        "daynight",
        "scan",
        "track",
        "version",
        "source_file",
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in df.columns
    ]

    df = normalize_curated_types(df)

    # Consolidar con el histórico existente.
    if incremental and output_file.exists():
        print("\nLeyendo histórico existente...")

        historical = pl.read_parquet(output_file)

        validate_historical_ids(historical)

        historical = normalize_curated_types(historical)

        previous_count = historical.height

        df = pl.concat(
            [historical, df],
            how="diagonal_relaxed",
        )

        df = df.unique(
            subset=["detection_id"],
            keep="last",
            maintain_order=True,
        )

        print(f"Registros históricos: {previous_count}")
    else:
        df = df.unique(
            subset=["detection_id"],
            keep="last",
            maintain_order=True,
        )

    df = df.sort(
        ["acquisition_date", "acq_time"]
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Escritura temporal para evitar dejar un Parquet
    # parcialmente escrito si ocurre un error.
    temporary_file = output_file.with_name(
        f".{output_file.stem}.tmp.parquet"
    )

    try:
        df.write_parquet(temporary_file)
        temporary_file.replace(output_file)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()

    print("\nTabla CURATED generada correctamente.")
    print(f"Registros finales: {df.height}")
    print(f"Archivo: {output_file}")

    return output_file


if __name__ == "__main__":
    build_detections()
