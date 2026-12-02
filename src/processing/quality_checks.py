
import json
from pathlib import Path

import polars as pl
from shapely.geometry import Point, shape


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "detecciones_misiones.parquet"
)

REFERENCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "reference"
    / "limite_misiones.geojson"
)


def load_province():
    with REFERENCE_FILE.open(encoding="utf-8") as file:
        geojson = json.load(file)

    features = geojson.get("features", [])

    if not features:
        raise RuntimeError("El GeoJSON no contiene geometrías.")

    return shape(features[0]["geometry"])


def check_quality(input_file: Path | None = None) -> dict:
    """
    Ejecuta controles de calidad sobre un Parquet de detecciones.

    Si algún control obligatorio falla, lanza RuntimeError.
    Si todos pasan, devuelve un resumen serializable para Airflow.
    """

    input_file = Path(input_file or DEFAULT_INPUT_FILE)

    if not input_file.exists():
        raise FileNotFoundError(
            f"No existe el archivo de entrada: {input_file}"
        )

    errors = 0
    warnings = 0

    def report(name, passed, detail):
        nonlocal errors

        status = "OK" if passed else "ERROR"
        print(f"[{status}] {name}: {detail}")

        if not passed:
            errors += 1

    def warn(name, detail):
        nonlocal warnings

        warnings += 1
        print(f"[AVISO] {name}: {detail}")

    print("Iniciando controles de calidad...\n")
    print(f"Archivo: {input_file}")

    df = pl.read_parquet(input_file)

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

    report(
        "Columnas obligatorias",
        not missing,
        f"Faltantes: {sorted(missing) if missing else 'ninguna'}",
    )

    if missing:
        raise RuntimeError(
            f"Faltan columnas obligatorias: {sorted(missing)}"
        )

    if df.height == 0:
        warn(
            "Sin detecciones",
            "El archivo está vacío, pero contiene las columnas obligatorias.",
        )

        print("\n" + "=" * 45)
        print("RESUMEN DE CALIDAD")
        print("=" * 45)
        print("Registros analizados: 0")
        print(f"Errores: {errors}")
        print(f"Avisos: {warnings}")

        print("\nResultado: APROBADO")

        return {
            "input_file": str(input_file),
            "records_analyzed": 0,
            "errors": errors,
            "warnings": warnings,
            "status": "approved",
        }

    report(
        "Archivo no vacío",
        True,
        f"{df.height} registros encontrados",
    )

    # Normalizar coordenadas para validarlas.
    coordinates = df.select(
        pl.col("latitude").cast(
            pl.Float64,
            strict=False,
        ),
        pl.col("longitude").cast(
            pl.Float64,
            strict=False,
        ),
    )

    invalid_coordinates = coordinates.filter(
        pl.col("latitude").is_null()
        | pl.col("longitude").is_null()
        | ~pl.col("latitude").is_finite()
        | ~pl.col("longitude").is_finite()
        | ~pl.col("latitude").is_between(-90, 90)
        | ~pl.col("longitude").is_between(-180, 180)
    )

    report(
        "Coordenadas válidas",
        invalid_coordinates.height == 0,
        f"{invalid_coordinates.height} coordenadas inválidas",
    )

    # Solo verificamos la ubicación de coordenadas válidas.
    valid_points = coordinates.filter(
        pl.col("latitude").is_not_null()
        & pl.col("longitude").is_not_null()
        & pl.col("latitude").is_finite()
        & pl.col("longitude").is_finite()
        & pl.col("latitude").is_between(-90, 90)
        & pl.col("longitude").is_between(-180, 180)
    )

    province = load_province()

    outside_count = sum(
        not province.covers(Point(lon, lat))
        for lat, lon in zip(
            valid_points["latitude"],
            valid_points["longitude"],
        )
    )

    report(
        "Ubicación geográfica",
        outside_count == 0,
        f"{outside_count} detecciones fuera de Misiones",
    )

    # Validar fechas.
    parsed_dates = df.select(
        pl.col("acq_date")
        .cast(pl.String)
        .str.to_date(
            format="%Y-%m-%d",
            strict=False,
        )
        .alias("parsed_date")
    )

    invalid_dates = parsed_dates["parsed_date"].null_count()

    report(
        "Fechas válidas",
        invalid_dates == 0,
        f"{invalid_dates} fechas inválidas",
    )

    # Validar FRP cuando la columna está disponible.
    if "frp" in df.columns:
        frp = df["frp"].cast(
            pl.Float64,
            strict=False,
        )

        negative_frp = frp.filter(
            frp.is_not_null() & (frp < 0)
        ).len()

        invalid_frp = frp.filter(
            frp.is_not_null() & ~frp.is_finite()
        ).len()

        null_frp = frp.null_count()

        report(
            "FRP no negativo",
            negative_frp == 0,
            f"{negative_frp} valores negativos",
        )

        report(
            "FRP finito",
            invalid_frp == 0,
            f"{invalid_frp} valores no finitos",
        )

        if null_frp > 0:
            warn(
                "FRP nulo",
                f"{null_frp} registros sin valor FRP",
            )
    else:
        warn(
            "FRP",
            "La columna no existe; se omitieron estos controles.",
        )

    # Buscar observaciones duplicadas.
    duplicate_key = [
        "source",
        "latitude",
        "longitude",
        "acq_date",
        "acq_time",
        "satellite",
        "instrument",
    ]

    duplicate_key = [
        column
        for column in duplicate_key
        if column in df.columns
    ]

    duplicate_groups = (
        df.group_by(duplicate_key)
        .len()
        .filter(pl.col("len") > 1)
        .height
    )

    report(
        "Duplicados",
        duplicate_groups == 0,
        f"{duplicate_groups} grupos de observaciones repetidas",
    )

    print("\n" + "=" * 45)
    print("RESUMEN DE CALIDAD")
    print("=" * 45)
    print(f"Registros analizados: {df.height}")
    print(f"Errores: {errors}")
    print(f"Avisos: {warnings}")

    if errors > 0:
        print("\nResultado: FALLIDO")
        raise RuntimeError(
            f"Los controles de calidad detectaron {errors} error(es)."
        )

    print("\nResultado: APROBADO")

    return {
        "input_file": str(input_file),
        "records_analyzed": df.height,
        "errors": errors,
        "warnings": warnings,
        "status": "approved",
    }


if __name__ == "__main__":
    check_quality()
