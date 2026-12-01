
from pathlib import Path

import duckdb
import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "curated"
    / "detecciones"
    / "detecciones.parquet"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "curated"
    / "resumen_diario"
    / "resumen_diario.parquet"
)


def build_daily_summary(
    input_file: Path | None = None,
    output_file: Path | None = None,
) -> Path:
    """
    Construye el resumen diario de detecciones utilizando DuckDB.

    Genera métricas generales y métricas separadas por instrumento.
    """

    input_file = Path(input_file or DEFAULT_INPUT_FILE)
    output_file = Path(output_file or DEFAULT_OUTPUT_FILE)

    if not input_file.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de entrada: {input_file}"
        )

    print("Construyendo resumen diario...")
    print(f"Entrada: {input_file}")

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = duckdb.connect(database=":memory:")

    try:
        connection.execute(
            """
            COPY (
                SELECT *
                FROM (
                    SELECT
                        acquisition_date AS date,

                        COUNT(*) AS total_detections,

                        COUNT(*) FILTER (
                            WHERE instrument = 'MODIS'
                        ) AS modis_detections,

                        COUNT(*) FILTER (
                            WHERE instrument = 'VIIRS'
                        ) AS viirs_detections,

                        COUNT(frp) AS frp_observations,
                        AVG(frp) AS average_frp,
                        MAX(frp) AS max_frp,

                        COUNT(frp) FILTER (
                            WHERE instrument = 'MODIS'
                        ) AS modis_frp_observations,

                        AVG(frp) FILTER (
                            WHERE instrument = 'MODIS'
                        ) AS modis_average_frp,

                        MAX(frp) FILTER (
                            WHERE instrument = 'MODIS'
                        ) AS modis_max_frp,

                        COUNT(frp) FILTER (
                            WHERE instrument = 'VIIRS'
                        ) AS viirs_frp_observations,

                        AVG(frp) FILTER (
                            WHERE instrument = 'VIIRS'
                        ) AS viirs_average_frp,

                        MAX(frp) FILTER (
                            WHERE instrument = 'VIIRS'
                        ) AS viirs_max_frp

                    FROM read_parquet(?)
                    GROUP BY acquisition_date
                )
                ORDER BY date
            )
            TO ?
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [
                str(input_file),
                str(output_file),
            ],
        )

    finally:
        connection.close()

    # Verificar el resultado generado.
    summary = pl.read_parquet(output_file).sort("date")

    if summary.is_empty():
        raise RuntimeError(
            "El resumen diario se generó vacío."
        )

    print("\nResumen diario generado correctamente.")
    print(f"Fechas procesadas: {summary.height}")
    print(f"Columnas: {len(summary.columns)}")
    print(f"Archivo: {output_file}")

    print("\nResultado:")
    print(summary)

    return output_file


if __name__ == "__main__":
    build_daily_summary()
