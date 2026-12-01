import uuid
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
import os

import polars as pl
import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

MAP_KEY = os.getenv("FIRMS_MAP_KEY")

# Fuentes satelitales seleccionadas.
SOURCES = [
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT",
    "MODIS_NRT",
]

DAY_RANGE = 5

# Rectángulo geográfico aproximado de Misiones.
WEST = -56.1
SOUTH = -28.2
EAST = -53.5
NORTH = -25.4


def download_latest() -> dict:
    """
    Descarga las fuentes de NASA FIRMS.

    Conserva los CSV originales y devuelve metadatos
    serializables para su transporte mediante XCom.
    """

    if not MAP_KEY:
        raise RuntimeError(
            "No se encontró FIRMS_MAP_KEY en el archivo .env"
        )

    output_dir = PROJECT_ROOT / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    area = f"{WEST},{SOUTH},{EAST},{NORTH}"

    downloaded_files = []
    source_results = []

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    run_id = uuid.uuid4().hex[:12]

    for source in SOURCES:
        url = (
            "https://firms.modaps.eosdis.nasa.gov/"
            f"api/area/csv/{MAP_KEY}/{source}/{area}/{DAY_RANGE}"
        )

        print(f"\nConsultando NASA FIRMS: {source}")

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()

        except requests.RequestException:
            raise RuntimeError(
                f"No se pudo descargar la fuente {source}."
            ) from None

        try:
            df = pl.read_csv(BytesIO(response.content))

        except Exception:
            raise RuntimeError(
                f"No se pudo interpretar el CSV de {source}."
            ) from None

        required_columns = {
            "latitude",
            "longitude",
            "acq_date",
        }

        if not required_columns.issubset(set(df.columns)):
            raise RuntimeError(
                f"La respuesta de {source} no contiene "
                "las columnas esperadas."
            )

        filename = (
            f"firms_{source.lower()}_{timestamp}_{run_id}.csv"
        )
        output_path = output_dir / filename
        temp_path = output_dir / f".{filename}.tmp"
        try:
            temp_path.write_bytes(response.content)
            temp_path.replace(output_path)
        finally:
            if temp_path.exists():
                 temp_path.unlink()


        relative_path = output_path.relative_to(
            PROJECT_ROOT
        ).as_posix()

        records_downloaded = df.height
        bytes_downloaded = len(response.content)

        downloaded_files.append(relative_path)

        source_results.append({
            "source": source,
            "records_downloaded": records_downloaded,
            "bytes_downloaded": bytes_downloaded,
            "file": relative_path,
        })

        print(f"Detecciones recibidas: {records_downloaded}")
        print(f"Tamaño descargado: {bytes_downloaded} bytes")
        print(f"Archivo: {relative_path}")

    total_records = sum(
        item["records_downloaded"]
        for item in source_results
    )

    result = {
        "files": downloaded_files,
        "sources": source_results,
        "total_records": total_records,
    }

    print("\nDescarga de todas las fuentes completada.")
    print(f"Total de detecciones recibidas: {total_records}")

    return result


if __name__ == "__main__":
    download_latest()
