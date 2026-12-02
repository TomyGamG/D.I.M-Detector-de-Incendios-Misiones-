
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

PRODUCT_TO_SOURCE = {
    "VIIRS_NOAA20_SP": "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA20_NRT": "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_SP": "VIIRS_NOAA21_NRT",
    "VIIRS_NOAA21_NRT": "VIIRS_NOAA21_NRT",
    "MODIS_SP": "MODIS_NRT",
    "MODIS_NRT": "MODIS_NRT",
}


def resolve_source(filename: str | Path) -> str:
    """Identifica el producto FIRMS y devuelve su fuente canónica."""

    filename = Path(filename).name.lower()

    for product, canonical_source in sorted(
        PRODUCT_TO_SOURCE.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if f"_{product.lower()}_" in filename:
            return canonical_source

    raise ValueError(
        f"No se reconoce la fuente del archivo: {filename}"
    )


def load_province():
    with REFERENCE_FILE.open(encoding="utf-8") as file:
        geojson = json.load(file)

    features = geojson["features"]

    if not features:
        raise RuntimeError("El GeoJSON no contiene geometrías.")

    return shape(features[0]["geometry"])



def _process_files_with_metrics(files: list[Path]) -> tuple[Path, dict]:
    """
    Procesa los archivos FIRMS y devuelve la ruta de salida
    junto con las métricas detalladas del procesamiento.
    """

    if not files:
        raise RuntimeError("No se recibieron archivos para procesar.")

    province = load_province()
    processed_frames = []

    source_metrics = {}

    for file_path in files:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo: {path}"
            )

        source = resolve_source(path.name)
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
                pl.Series(
                    "inside_misiones",
                    inside,
                    dtype=pl.Boolean,
                )
            )
            .filter(pl.col("inside_misiones"))
            .drop("inside_misiones")
            .with_columns(
                pl.lit(source).alias("source"),
                pl.lit(path.name).alias("source_file"),
            )
        )

        metrics = source_metrics.setdefault(
            source,
            {
                "records_received": 0,
                "records_inside": 0,
                "records_outside": 0,
                "duplicates_removed": 0,
                "records_processed": 0,
            },
        )

        metrics["records_received"] += df.height
        metrics["records_inside"] += valid.height
        metrics["records_outside"] += df.height - valid.height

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

    # Contabilizar cuántos registros quedaron por fuente
    # después de eliminar duplicados.
    processed_by_source = {
        row["source"]: row["len"]
        for row in result.group_by("source").len().to_dicts()
    }

    for source, metrics in source_metrics.items():
        processed = processed_by_source.get(source, 0)

        metrics["records_processed"] = processed
        metrics["duplicates_removed"] = (
            metrics["records_inside"] - processed
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "detecciones_misiones.parquet"
    result.write_parquet(output_file)

    print("\nProcesamiento finalizado.")
    print("Detecciones procesadas:", result.height)
    print("Archivo:", output_file.relative_to(PROJECT_ROOT))

    total_metrics = {
        "records_received": sum(
            item["records_received"]
            for item in source_metrics.values()
        ),
        "records_inside": sum(
            item["records_inside"]
            for item in source_metrics.values()
        ),
        "records_outside": sum(
            item["records_outside"]
            for item in source_metrics.values()
        ),
        "duplicates_removed": sum(
            item["duplicates_removed"]
            for item in source_metrics.values()
        ),
        "records_processed": result.height,
        "sources": source_metrics,
    }

    if result.height > 0:
        print("\nResumen por fuente:")
        print(
            result.group_by("source")
            .len()
            .sort("source")
        )

    return output_file, total_metrics


def process_files(files: list[Path]) -> Path:
    """
    Mantiene la interfaz original para los consumidores existentes.
    """

    output_file, _ = _process_files_with_metrics(files)
    return output_file


def process_files_with_metrics(files: list[Path]) -> tuple[Path, dict]:
    """
    Procesa archivos y devuelve también las métricas detalladas.
    """

    return _process_files_with_metrics(files)


def process_detections() -> Path:
    """
    Modo manual: procesa todos los CSV históricos
    de las fuentes seleccionadas.
    """

    files = [
        path
        for path in RAW_DIR.glob("*.csv")
        if any(
            f"_{product.lower()}_" in path.name.lower()
            for product in PRODUCT_TO_SOURCES
        )
    ]

    return process_files(sorted(files))


if __name__ == "__main__":
    process_detections()
