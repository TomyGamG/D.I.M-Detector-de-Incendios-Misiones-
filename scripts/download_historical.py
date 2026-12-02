
import hashlib
import json
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.ingestion.firms_client import (
    MAP_KEY,
    SOURCES,
    WEST,
    SOUTH,
    EAST,
    NORTH,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "data" / "historical" / "raw"
MANIFEST_FILE = PROJECT_ROOT / "data" / "historical" / "manifest.json"

# Período histórico objetivo: un año.
START_DATE = date(2025, 12, 3)
END_DATE = date(2026, 12, 2)

BLOCK_DAYS = 5
REQUEST_TIMEOUT = 90
REQUEST_DELAY = 0.5

REQUIRED_COLUMNS = {
    "latitude",
    "longitude",
    "acq_date",
}

# Productos disponibles según el período histórico.
SP_SOURCES = [
    "VIIRS_NOAA20_SP",
    "VIIRS_NOAA21_SP",
    "MODIS_SP",
]

PRODUCT_TO_SOURCE = {
    "VIIRS_NOAA20_SP": "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA20_NRT": "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_SP": "VIIRS_NOAA21_NRT",
    "VIIRS_NOAA21_NRT": "VIIRS_NOAA21_NRT",
    "MODIS_SP": "MODIS_NRT",
    "MODIS_NRT": "MODIS_NRT",
}

PRODUCT_WINDOWS = [
    (
        START_DATE,
        date(2026, 8, 31),
        SP_SOURCES,
    ),
    (
        date(2026, 9, 1),
        date(2026, 9, 3),
        SOURCES,
    ),
]


def build_blocks(start_date, end_date):
    """Genera bloques consecutivos de hasta cinco días."""

    blocks = []
    current = start_date

    while current <= end_date:
        block_end = min(
            current + timedelta(days=BLOCK_DAYS - 1),
            end_date,
        )

        blocks.append((current, block_end))
        current = block_end + timedelta(days=1)

    return blocks


def build_download_plan():
    """Construye el plan de descarga respetando la disponibilidad."""

    plan = []

    for window_start, window_end, products in PRODUCT_WINDOWS:
        blocks = build_blocks(window_start, window_end)

        for start, end in blocks:
            for product in products:
                plan.append((product, start, end))

    return plan


def load_manifest():
    """Carga el manifiesto o crea uno vacío."""

    if not MANIFEST_FILE.exists():
        return {"blocks": {}}

    try:
        manifest = json.loads(
            MANIFEST_FILE.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError) as error:
        raise RuntimeError(
            "No se pudo leer el manifiesto histórico."
        ) from error

    if not isinstance(manifest, dict):
        raise RuntimeError("El manifiesto tiene un formato inválido.")

    if not isinstance(manifest.get("blocks"), dict):
        raise RuntimeError(
            "El manifiesto no contiene un registro válido de bloques."
        )

    return manifest


def save_manifest(manifest):
    """Guarda el manifiesto mediante escritura atómica."""

    MANIFEST_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = MANIFEST_FILE.with_name(
        ".manifest.tmp.json"
    )

    try:
        temporary_file.write_text(
            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        temporary_file.replace(MANIFEST_FILE)

    finally:
        if temporary_file.exists():
            temporary_file.unlink()


def calculate_sha256(content):
    return hashlib.sha256(content).hexdigest()


def create_session():
    """Configura reintentos ante errores HTTP temporales."""

    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
    )

    adapter = HTTPAdapter(max_retries=retry)

    session = requests.Session()
    session.mount("https://", adapter)

    return session


def validate_csv(content, source, start, end):
    """Comprueba estructura y fechas del CSV recibido."""

    try:
        df = pl.read_csv(BytesIO(content))
    except Exception as error:
        raise RuntimeError(
            f"El CSV de {source} no pudo interpretarse."
        ) from error

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Respuesta inválida de {source}: "
            f"faltan columnas {sorted(missing)}."
        )

    dates = df["acq_date"].cast(pl.String).to_list()

    for value in dates:
        try:
            acquisition_date = date.fromisoformat(value)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"Fecha inválida en la respuesta de {source}: {value}"
            ) from error

        if not start <= acquisition_date <= end:
            raise RuntimeError(
                f"La respuesta de {source} contiene una fecha "
                f"fuera del bloque: {value}."
            )

    return df.height


def download_block(session, source, start, end):
    """Descarga un bloque de un producto FIRMS."""

    area = f"{WEST},{SOUTH},{EAST},{NORTH}"
    days = (end - start).days + 1

    url = (
        "https://firms.modaps.eosdis.nasa.gov/"
        f"api/area/csv/{MAP_KEY}/{source}/{area}/"
        f"{days}/{start.isoformat()}"
    )

    response = session.get(
        url,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    content = response.content

    if not content:
        raise RuntimeError(
            f"La respuesta de {source} está vacía."
        )

    records = validate_csv(
        content,
        source,
        start,
        end,
    )

    return content, records


def block_key(source, start, end):
    return f"{source}|{start.isoformat()}|{end.isoformat()}"


def is_block_complete(manifest, key, output_file):
    """Comprueba archivo, registro y hash antes de omitir una descarga."""

    record = manifest["blocks"].get(key)

    if not isinstance(record, dict) or not output_file.exists():
        return False

    if record.get("status") not in {"downloaded", "empty"}:
        return False

    try:
        current_hash = hashlib.sha256(
            output_file.read_bytes()
        ).hexdigest()
    except OSError:
        return False

    return current_hash == record.get("sha256")


def save_csv(content, output_file):
    """Guarda el CSV sin dejar archivos parcialmente escritos."""

    temporary_file = output_file.with_name(
        f".{output_file.name}.tmp"
    )

    try:
        temporary_file.write_bytes(content)
        temporary_file.replace(output_file)

    finally:
        if temporary_file.exists():
            temporary_file.unlink()


def print_download_plan(plan):
    """Muestra el plan sin realizar solicitudes HTTP."""

    print("\nPLAN DE DESCARGA HISTÓRICA NASA FIRMS")
    print(f"Período objetivo: {START_DATE} a {END_DATE}")
    print(f"Consultas nuevas previstas: {len(plan)}")

    counts = Counter(source for source, _, _ in plan)

    print("\nConsultas por producto:")

    for source, count in sorted(counts.items()):
        source_blocks = [
            (start, end)
            for product, start, end in plan
            if product == source
        ]

        print(
            f"{source}: {count} bloques, "
            f"{source_blocks[0][0]} a {source_blocks[-1][1]}"
        )

    durations = Counter(
        (end - start).days + 1
        for _, start, end in plan
    )

    print("\nDuración de los bloques:")

    for days, count in sorted(durations.items()):
        print(f"{days} días: {count} bloques")

    print("\nPrimer bloque:", plan[0])
    print("Último bloque:", plan[-1])


def download_historical():
    """Descarga los bloques históricos faltantes y verifica los existentes."""

    if not MAP_KEY:
        raise RuntimeError(
            "No se encontró FIRMS_MAP_KEY en el archivo .env."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_manifest()
    session = create_session()

    plan = build_download_plan()

    total_blocks = len(plan)
    completed = 0
    skipped = 0
    total_records = 0

    print("INICIO DE DESCARGA HISTÓRICA NASA FIRMS")
    print(f"Período objetivo: {START_DATE} a {END_DATE}")
    print(f"Consultas previstas: {total_blocks}")
    print("Se conservarán los bloques históricos ya verificados.")

    try:
        for source, start, end in plan:
            key = block_key(source, start, end)

            filename = (
                f"firms_{source.lower()}_"
                f"{start.isoformat()}_{end.isoformat()}.csv"
            )

            output_file = OUTPUT_DIR / filename

            if is_block_complete(
                manifest,
                key,
                output_file,
            ):
                record = manifest["blocks"][key]

                skipped += 1
                total_records += record["records"]

                print(
                    f"[OMITIDO] {source} "
                    f"{start} a {end}: "
                    "archivo verificado."
                )
                continue

            print(
                f"\n[{completed + skipped + 1}/{total_blocks}] "
                f"Descargando {source}: {start} a {end}"
            )

            content, records = download_block(
                session,
                source,
                start,
                end,
            )

            save_csv(content, output_file)

            file_hash = calculate_sha256(content)

            manifest["blocks"][key] = {
                "source": source,
                "canonical_source": PRODUCT_TO_SOURCE[source],
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "file": output_file.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "records": records,
                "bytes": len(content),
                "sha256": file_hash,
                "status": "downloaded" if records else "empty",
                "downloaded_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            save_manifest(manifest)

            completed += 1
            total_records += records

            print(f"Registros: {records}")
            print(f"Archivo: {filename}")

            time.sleep(REQUEST_DELAY)

    finally:
        session.close()

    print("\nDESCARGA HISTÓRICA FINALIZADA")
    print(f"Bloques descargados: {completed}")
    print(f"Bloques omitidos: {skipped}")
    print(f"Registros recibidos: {total_records}")
    print(f"Manifiesto: {MANIFEST_FILE}")


if __name__ == "__main__":
    import sys

    if "--plan" in sys.argv:
        print_download_plan(build_download_plan())
    else:
        download_historical()
