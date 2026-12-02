
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import polars as pl

from src.ingestion.firms_client import SOURCES
from src.processing.filter_misiones import (PRODUCT_TO_SOURCE, process_files)
from src.processing.quality_checks import check_quality
from src.curation.build_detections import build_detections
from src.curation.build_daily_summary import build_daily_summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_FILE = PROJECT_ROOT / "data" / "historical" / "manifest.json"

PROCESSED_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "detecciones_misiones.parquet"
)

CURATED_FILE = (
    PROJECT_ROOT
    / "data"
    / "curated"
    / "detecciones"
    / "detecciones.parquet"
)

SUMMARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "curated"
    / "resumen_diario"
    / "resumen_diario.parquet"
)


def load_manifest():
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el manifiesto: {MANIFEST_FILE}"
        )

    manifest = json.loads(
        MANIFEST_FILE.read_text(encoding="utf-8")
    )

    if not isinstance(manifest.get("blocks"), dict):
        raise RuntimeError("El manifiesto tiene un formato inválido.")

    return manifest["blocks"]


def verify_file(record):
    """Verifica existencia e integridad del CSV histórico."""

    file_path = PROJECT_ROOT / record["file"]

    if not file_path.exists():
        raise FileNotFoundError(
            f"No se encontró el CSV histórico: {file_path}"
        )

    file_hash = hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()

    if file_hash != record["sha256"]:
        raise RuntimeError(
            f"El hash del archivo no coincide: {file_path.name}"
        )

    return file_path


def group_blocks(records):
    """Agrupa las tres fuentes correspondientes a cada período."""

    grouped = defaultdict(dict)

    for record in records.values():
        period = (
            record["start_date"],
            record["end_date"],
        )

        # Los registros nuevos incluyen canonical_source.
        # Los anteriores se normalizan a partir de source.
        source = (
            record.get("canonical_source")
            or PRODUCT_TO_SOURCE.get(
                record["source"],
                record["source"],
            )
        )

        if source not in SOURCES:
            raise RuntimeError(
                f"Fuente desconocida en el bloque {period}: "
                f"{record['source']}"
            )

        if source in grouped[period]:
            raise RuntimeError(
                f"Fuente duplicada en el bloque {period}: {source}"
            )

        grouped[period][source] = record

    for period, sources in grouped.items():
        missing = set(SOURCES) - set(sources)

        if missing:
            raise RuntimeError(
                f"Faltan fuentes en el bloque {period}: "
                f"{sorted(missing)}"
            )

    return sorted(grouped.items())


def process_historical():
    records = load_manifest()
    blocks = group_blocks(records)

    print("=" * 55)
    print("PROCESAMIENTO HISTÓRICO NASA FIRMS")
    print("=" * 55)
    print(f"Bloques encontrados: {len(blocks)}")

    total_downloaded = 0
    total_inside = 0
    total_skipped = 0
    total_curated = 0

    for index, (period, sources) in enumerate(blocks, start=1):
        start, end = period

        print("\n" + "=" * 55)
        print(f"BLOQUE {index}/{len(blocks)}")
        print(f"Período: {start} a {end}")
        print("=" * 55)

        files = []

        for source in SOURCES:
            record = sources[source]

            if record["status"] not in {"downloaded", "empty"}:
                raise RuntimeError(
                    f"Estado inválido para {source}: "
                    f"{record['status']}"
                )

            file_path = verify_file(record)
            files.append(file_path)

            total_downloaded += record["records"]

        processed_file = process_files(files)

        processed_df = pl.read_parquet(processed_file)
        detections_inside = processed_df.height

        total_inside += detections_inside

        print(
            f"\nDetecciones dentro de Misiones: "
            f"{detections_inside}"
        )

        if detections_inside == 0:
            print(
                "Bloque sin detecciones dentro de Misiones. "
                "Se omiten calidad y curación."
            )

            total_skipped += 1
            continue

        quality = check_quality(processed_file)

        if quality["status"] != "approved":
            raise RuntimeError(
                f"Calidad no aprobada para el bloque {start} a {end}."
            )

        curated_file = build_detections(
            input_file=processed_file,
            output_file=CURATED_FILE,
            incremental=True,
        )

        curated_df = pl.read_parquet(curated_file)
        total_curated = curated_df.height

        print("\nBloque incorporado correctamente.")
        print(f"Histórico acumulado: {total_curated}")

    if not CURATED_FILE.exists():
        raise RuntimeError(
            "No se generó la tabla CURATED histórica."
        )

    print("\n" + "=" * 55)
    print("GENERANDO RESUMEN DIARIO")
    print("=" * 55)

    summary_file = build_daily_summary(
        input_file=CURATED_FILE,
        output_file=SUMMARY_FILE,
    )

    summary_df = pl.read_parquet(summary_file)

    final_df = pl.read_parquet(CURATED_FILE)

    print("\n" + "=" * 55)
    print("PROCESAMIENTO HISTÓRICO FINALIZADO")
    print("=" * 55)
    print(f"Bloques procesados: {len(blocks)}")
    print(f"Registros descargados: {total_downloaded}")
    print(f"Detecciones dentro de Misiones: {total_inside}")
    print(f"Bloques sin detecciones: {total_skipped}")
    print(f"Detecciones CURATED finales: {final_df.height}")
    print(f"Días con detecciones: {summary_df.height}")
    print(f"Archivo CURATED: {CURATED_FILE}")
    print(f"Resumen diario: {summary_file}")


if __name__ == "__main__":
    process_historical()
