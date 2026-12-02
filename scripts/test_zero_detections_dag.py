import hashlib
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import pendulum
import polars as pl
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------
# Utilidades
# ---------------------------------------------------------

def tree_hash(directory: Path) -> str:
    """Calcula una huella de todos los archivos de un directorio."""

    digest = hashlib.sha256()

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue

        digest.update(path.relative_to(directory).as_posix().encode())

        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

    return digest.hexdigest()


def run_state(run) -> str:
    value = run.state
    return str(getattr(value, "value", value)).lower()


# ---------------------------------------------------------
# Importar módulos del proyecto
# ---------------------------------------------------------

from src.processing import filter_misiones as filtering
from src.processing import quality_checks
from src.curation import build_detections as curation
from src.curation import build_daily_summary as daily
from src.analytics import thermal_anomalies as thermal
from src.analytics import sensor_temporal_analysis as sensors
from src.observability import run_logger


# ---------------------------------------------------------
# Verificar datos originales
# ---------------------------------------------------------

DATA_DIR = PROJECT_ROOT / "data"

CURATED_SOURCE = (
    DATA_DIR
    / "curated"
    / "detecciones"
    / "detecciones.parquet"
)

REFERENCE_SOURCE = (
    DATA_DIR
    / "reference"
    / "limite_misiones.geojson"
)

if not CURATED_SOURCE.exists():
    raise FileNotFoundError(CURATED_SOURCE)

if not REFERENCE_SOURCE.exists():
    raise FileNotFoundError(REFERENCE_SOURCE)

production_curated = pl.read_parquet(CURATED_SOURCE)

if production_curated.height != 7759:
    raise AssertionError(
        f"Se esperaban 7759 detecciones, "
        f"se encontraron {production_curated.height}."
    )

if "detection_id" not in production_curated.columns:
    raise AssertionError("No existe detection_id en CURATED.")

if production_curated["detection_id"].n_unique() != production_curated.height:
    raise AssertionError("El CURATED original tiene IDs duplicados.")

production_hash = tree_hash(DATA_DIR)

print("\nCURATED original:", production_curated.height)
print("IDs únicos:", production_curated["detection_id"].n_unique())
print("Huella inicial de data/:", production_hash)


# ---------------------------------------------------------
# Crear entorno temporal
# ---------------------------------------------------------

temporary = tempfile.TemporaryDirectory(
    prefix="incendios_dag_test_"
)

TEST_ROOT = Path(temporary.name)

def test_path(*parts) -> Path:
    path = TEST_ROOT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


curated_test = test_path(
    "data", "curated", "detecciones", "detecciones.parquet"
)

reference_test = test_path(
    "data", "reference", "limite_misiones.geojson"
)

shutil.copy2(CURATED_SOURCE, curated_test)
shutil.copy2(REFERENCE_SOURCE, reference_test)


# ---------------------------------------------------------
# Redirigir todos los módulos a TEST_ROOT
# ---------------------------------------------------------

filtering.PROJECT_ROOT = TEST_ROOT
filtering.RAW_DIR = test_path("data", "raw")
filtering.REFERENCE_FILE = reference_test
filtering.OUTPUT_DIR = test_path("data", "processed")

curation.PROJECT_ROOT = TEST_ROOT
curation.DEFAULT_INPUT_FILE = test_path(
    "data", "processed", "detecciones_misiones.parquet"
)
curation.DEFAULT_OUTPUT_FILE = curated_test

daily.PROJECT_ROOT = TEST_ROOT
daily.DEFAULT_INPUT_FILE = curated_test
daily.DEFAULT_OUTPUT_FILE = test_path(
    "data", "curated", "resumen_diario", "resumen_diario.parquet"
)

thermal.PROJECT_ROOT = TEST_ROOT
thermal.DEFAULT_INPUT_FILE = curated_test
thermal.DEFAULT_OUTPUT_DIR = test_path(
    "data", "gold", "thermal_anomalies"
)

sensors.PROJECT_ROOT = TEST_ROOT
sensors.DEFAULT_INPUT_FILE = curated_test
sensors.DEFAULT_OUTPUT_DIR = test_path(
    "data", "gold", "sensor_analysis"
)

run_logger.PROJECT_ROOT = TEST_ROOT
run_logger.RUNS_DIR = test_path(
    "data", "metadata", "pipeline_runs"
)


# ---------------------------------------------------------
# Simulación de NASA FIRMS
# ---------------------------------------------------------

HEADER = (
    "latitude,longitude,brightness,scan,track,acq_date,"
    "acq_time,satellite,instrument,confidence,version,"
    "bright_t31,frp,daynight"
)

SOURCES = [
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT",
    "MODIS_NRT",
]


def download_success() -> dict:
    """Simula tres respuestas HTTP válidas sin detecciones."""

    raw_dir = filtering.RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)

    files = []
    source_results = []

    for source in SOURCES:
        filename = f"firms_{source.lower()}_test.csv"
        output = raw_dir / filename

        output.write_text(
            HEADER + "\n",
            encoding="utf-8",
        )

        files.append(
            output.relative_to(TEST_ROOT).as_posix()
        )

        source_results.append({
            "source": source,
            "rows": 0,
            "bytes": output.stat().st_size,
        })

    return {
        "files": files,
        "sources": source_results,
        "total_records": 0,
    }


def download_failure() -> dict:
    """Simula una respuesta HTTP fallida de FIRMS."""

    raise requests.exceptions.HTTPError(
        "503 Service Unavailable (simulado)"
    )


# ---------------------------------------------------------
# Cargar el DAG y aplicar las simulaciones
# ---------------------------------------------------------

dag_file = PROJECT_ROOT / "dags" / "incendios_misiones.py"

spec = importlib.util.spec_from_file_location(
    "incendios_misiones_integration_test",
    dag_file,
)

dag_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dag_module
spec.loader.exec_module(dag_module)

dag_module.PROJECT_ROOT = TEST_ROOT
dag_module.download_latest = download_success
dag_module.process_files = filtering.process_files

dag = dag_module.incendios_misiones_etl()

# Evitamos esperar los reintentos configurados para producción.
for task in dag.tasks:
    task.retries = 0

print("\nDAG cargado:", dag.dag_id)
print("Tareas:", len(dag.tasks))


# ---------------------------------------------------------
# ESCENARIO A: tres fuentes sin detecciones
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("ESCENARIO A: CERO DETECCIONES")
print("=" * 65)

run_success = dag.test(
    logical_date=pendulum.datetime(
        2026, 12, 2, tz="UTC"
    ),
)

if run_state(run_success) != "success":
    raise AssertionError(
        f"El DAG debía finalizar correctamente. "
        f"Estado: {run_state(run_success)}"
    )

record_success = run_logger.get_run_record(run_success.run_id)

if record_success["execution"]["status"] != "success":
    raise AssertionError("La observabilidad no registró success.")

# Procesamiento vacío con esquema válido.
processed_file = (
    TEST_ROOT
    / "data"
    / "processed"
    / "detecciones_misiones.parquet"
)

processed = pl.read_parquet(processed_file)

assert processed.height == 0
assert {"latitude", "longitude", "acq_date"}.issubset(
    processed.columns
)

# CURATED histórico conservado.
curated_after = pl.read_parquet(curated_test)

assert curated_after.height == 7759
assert curated_after["detection_id"].n_unique() == 7759

assert (
    record_success["stages"]["curation"]["metrics"]
    ["no_new_detections"]
    is True
)

assert (
    record_success["stages"]["curation"]["metrics"]
    ["records_added"]
    == 0
)

# Resumen diario.
daily_file = (
    TEST_ROOT
    / "data"
    / "curated"
    / "resumen_diario"
    / "resumen_diario.parquet"
)

daily_df = pl.read_parquet(daily_file)

assert daily_df["total_detections"].sum() == 7759

# Anomalías térmicas.
thermal_files = sorted(
    (TEST_ROOT / "data" / "gold" / "thermal_anomalies").glob("*.parquet")
)

thermal_rows = sorted(
    pl.read_parquet(path).height
    for path in thermal_files
)

assert len(thermal_files) == 2
assert thermal_rows == [239, 7759]

# Análisis de sensores.
sensor_files = sorted(
    (TEST_ROOT / "data" / "gold" / "sensor_analysis").glob("*.parquet")
)

sensor_rows = sorted(
    pl.read_parquet(path).height
    for path in sensor_files
)

assert len(sensor_files) == 3
assert sensor_rows == [3, 4, 552]

# Todas las etapas deben quedar exitosas.
for stage, details in record_success["stages"].items():
    if details["status"] != "success":
        raise AssertionError(
            f"La etapa {stage} terminó como {details['status']}."
        )

print("\nPASS: las tres fuentes fueron procesadas.")
print("PASS: el Parquet procesado contiene cero filas.")
print("PASS: el CURATED conserva sus 7759 detecciones.")
print("PASS: los IDs siguen siendo únicos.")
print("PASS: el resumen diario conserva el total histórico.")
print("PASS: las anomalías térmicas fueron regeneradas.")
print("PASS: el análisis de sensores fue regenerado.")
print("PASS: todas las etapas finalizaron correctamente.")


# ---------------------------------------------------------
# ESCENARIO B: error HTTP durante la ingesta
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("ESCENARIO B: FALLO HTTP")
print("=" * 65)

dag_module.download_latest = download_failure

run_failure = dag.test(
    logical_date=pendulum.datetime(
        2026, 12, 3, tz="UTC"
    ),
)

if run_state(run_failure) != "failed":
    raise AssertionError(
        f"El DAG debía fallar. Estado: {run_state(run_failure)}"
    )

record_failure = run_logger.get_run_record(run_failure.run_id)

assert record_failure["execution"]["status"] == "failed"
assert record_failure["execution"]["failed_stage"] == "ingestion"

print("PASS: el error HTTP provocó el fallo del DAG.")
print("PASS: la observabilidad registró la etapa ingestion.")
print("PASS: el error no se interpretó como cero detecciones.")


# ---------------------------------------------------------
# Integridad de producción
# ---------------------------------------------------------

production_hash_after = tree_hash(DATA_DIR)

if production_hash_after != production_hash:
    raise AssertionError(
        "Los archivos de producción fueron modificados."
    )

print("\nPASS: los archivos de producción permanecen intactos.")
print("\n" + "=" * 65)
print("PRUEBA INTEGRAL COMPLETADA CORRECTAMENTE")
print("=" * 65)

temporary.cleanup()
