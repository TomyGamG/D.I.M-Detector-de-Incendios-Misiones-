
import json
from pathlib import Path

import polars as pl
from shapely.geometry import shape, Point


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
REFERENCE_FILE = (
    PROJECT_ROOT / "data" / "reference" / "limite_misiones.geojson"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

SOURCES = [
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT",
    "MODIS_NRT",
]


def load_province():
    with REFERENCE_FILE.open(encoding="utf-8") as file:
        geojson = json.load(file)

    features = geojson["features"]

    if not features:
        raise RuntimeError("El GeoJSON no contiene geometrías.")

    return shape(features[0]["geometry"])


def process_files(files: list[Path]) -> Path:
    """
    Procesa exclusivamente los archivos recibidos.

    Filtra las detecciones que están dentro de Misiones,
    agrega información de procedencia y elimina duplicados
    dentro de cada fuente.
    """

    if not files:
        raise RuntimeError("No se recibieron archivos para procesar.")

    province = load_province()
    processed_frames = []

    for file_path in files:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo: {path}"
            )

        source = next(
            (
                source
                for source in SOURCES
                if f"_{source.lower()}_" in path.name
            ),
            None,
        )

        if source is None:
            raise ValueError(
                f"No se reconoce la fuente del archivo: {path.name}"
            )

        df = pl.read_csv(path)

        required = {
            "latitude",
            "longitude",
            "acq_date",
        }

        missing = required - set(df.columns)

        if missing:
            raise RuntimeError(
                f"Faltan columnas en {path.name}: {sorted(missing)}"
            )

        inside = [
            province.covers(Point(longitude, latitude))
            for latitude, longitude in zip(
                df["latitude"],
                df["longitude"],
            )
        ]

        valid = (
            df.with_columns(
                pl.Series("inside_misiones", inside, dtype=pl.Boolean,)
            )
            .filter(pl.col("inside_misiones"))
            .drop("inside_misiones")
            .with_columns(
                pl.lit(source).alias("source"),
                pl.lit(path.name).alias("source_file"),
            )
        )

        print(
            f"{source}: {df.height} recibidas, "
            f"{valid.height} dentro de Misiones."
        )

        processed_frames.append(valid)

    result = pl.concat(
        processed_frames,
        how="diagonal_relaxed",
    )

    dedup_columns = [
        "source",
        "latitude",
        "longitude",
        "acq_date",
        "acq_time",
        "satellite",
        "instrument",
    ]

    dedup_columns = [
        column
        for column in dedup_columns
        if column in result.columns
    ]

    result = result.unique(
        subset=dedup_columns,
        maintain_order=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "detecciones_misiones.parquet"
    result.write_parquet(output_file)

    print("\nProcesamiento finalizado.")
    print("Detecciones dentro de Misiones:", result.height)
    print("Archivo:", output_file.relative_to(PROJECT_ROOT))

    if result.height > 0:
        print("\nResumen por fuente:")
        print(
            result.group_by("source")
            .len()
            .sort("source")
        )

    return output_file


def process_detections() -> Path:
    """
    Modo manual: procesa todos los CSV históricos
    de las fuentes seleccionadas.
    """

    files = [
        path
        for path in RAW_DIR.glob("firms_*.csv")
        if any(
            f"_{source.lower()}_" in path.name
            for source in SOURCES
        )
    ]

    return process_files(sorted(files))


if __name__ == "__main__":
    process_detections()
