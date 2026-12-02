
from datetime import date

import polars as pl
import pytest

from src.analytics import thermal_anomalies


def create_parquet(tmp_path, filename, rows):
    path = tmp_path / filename
    pl.DataFrame(rows).write_parquet(path)
    return path


def make_detection(source, acquisition_date, frp):
    return {
        "source": source,
        "acquisition_date": acquisition_date,
        "frp": frp,
    }


def test_calculate_iqr_limit():
    values = pl.Series("frp", [1.0, 2.0, 3.0, 4.0, 5.0])

    result = thermal_anomalies.calculate_iqr_limit(values)

    assert result == pytest.approx(7.0)


def test_calculate_iqr_limit_ignores_nulls():
    values = pl.Series("frp", [1.0, 2.0, None, 3.0, 4.0, 5.0])

    result = thermal_anomalies.calculate_iqr_limit(values)

    assert result == pytest.approx(7.0)


def test_build_detection_anomalies_calculates_limits_by_source(tmp_path):
    rows = [
        make_detection("SOURCE_A", date(2026, 11, 25), 1.0),
        make_detection("SOURCE_A", date(2026, 11, 25), 2.0),
        make_detection("SOURCE_A", date(2026, 11, 25), 3.0),
        make_detection("SOURCE_A", date(2026, 11, 25), 4.0),
        make_detection("SOURCE_A", date(2026, 11, 25), 100.0),

        make_detection("SOURCE_B", date(2026, 11, 25), 10.0),
        make_detection("SOURCE_B", date(2026, 11, 25), 20.0),
        make_detection("SOURCE_B", date(2026, 11, 25), 30.0),
        make_detection("SOURCE_B", date(2026, 11, 25), 40.0),
        make_detection("SOURCE_B", date(2026, 11, 25), 50.0),
    ]

    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        rows,
    )

    output_file = tmp_path / "detection_anomalies.parquet"

    thermal_anomalies.build_detection_anomalies(
        input_file,
        output_file,
    )

    result = pl.read_parquet(output_file)

    source_a = result.filter(pl.col("source") == "SOURCE_A")
    source_b = result.filter(pl.col("source") == "SOURCE_B")

    assert source_a["frp_iqr_limit"].unique().to_list() == [
        pytest.approx(7.0)
    ]

    assert source_b["frp_iqr_limit"].unique().to_list() == [
        pytest.approx(70.0)
    ]

    assert source_a.filter(
        pl.col("is_frp_anomaly")
    ).height == 1

    assert source_b.filter(
        pl.col("is_frp_anomaly")
    ).height == 0


def test_build_detection_anomalies_preserves_null_frp(tmp_path):
    rows = [
        make_detection("SOURCE_A", date(2026, 11, 25), 1.0),
        make_detection("SOURCE_A", date(2026, 11, 25), 2.0),
        make_detection("SOURCE_A", date(2026, 11, 25), 3.0),
        make_detection("SOURCE_A", date(2026, 11, 25), 4.0),
        make_detection("SOURCE_A", date(2026, 11, 25), None),
    ]

    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        rows,
    )

    output_file = tmp_path / "detection_anomalies.parquet"

    thermal_anomalies.build_detection_anomalies(
        input_file,
        output_file,
    )

    result = pl.read_parquet(output_file)

    null_row = result.filter(pl.col("frp").is_null())

    assert null_row.height == 1
    assert null_row["is_frp_anomaly"].item() is False


def test_build_detection_anomalies_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        thermal_anomalies.build_detection_anomalies(
            tmp_path / "missing.parquet",
            tmp_path / "output.parquet",
        )


def test_build_daily_anomalies_detects_count_and_frp_separately(tmp_path):
    rows = []

    daily_data = [
        (date(2026, 11, 25), [10.0]),
        (date(2026, 11, 26), [10.0]),
        (date(2026, 11, 27), [10.0]),
        (date(2026, 11, 28), [10.0]),
        (date(2026, 11, 29), [1000.0]),
    ]

    for acquisition_date, frp_values in daily_data:
        for frp in frp_values:
            rows.append(
                make_detection(
                    "SOURCE_A",
                    acquisition_date,
                    frp,
                )
            )

    # Agregamos muchas detecciones a una jornada,
    # pero con FRP individual baja.
    rows.extend(
        make_detection("SOURCE_A", date(2026, 11, 30), 1.0)
        for _ in range(10)
    )

    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        rows,
    )

    output_file = tmp_path / "daily_anomalies.parquet"

    thermal_anomalies.build_daily_anomalies(
        input_file,
        output_file,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 6

    high_count_day = result.filter(
        pl.col("acquisition_date") == date(2026, 11, 30)
    ).row(0, named=True)

    assert high_count_day["is_count_anomaly"] is True

    high_frp_day = result.filter(
        pl.col("acquisition_date") == date(2026, 11, 29)
    ).row(0, named=True)

    assert high_frp_day["is_frp_anomaly"] is True

def test_build_daily_anomalies_preserves_null_frp_total(tmp_path):
    rows = []

    # Cinco días con FRP conocida.
    for day in range(25, 30):
        rows.append(
            make_detection(
                "SOURCE_A",
                date(2026, 11, day),
                10.0,
            )
        )

    # Un día cuyas detecciones tienen FRP nula.
    rows.append(
        make_detection(
            "SOURCE_A",
            date(2026, 11, 30),
            None,
        )
    )

    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        rows,
    )

    output_file = tmp_path / "daily_anomalies.parquet"

    thermal_anomalies.build_daily_anomalies(
        input_file,
        output_file,
    )

    result = pl.read_parquet(output_file)

    null_day = result.filter(
        pl.col("acquisition_date") == date(2026, 11, 30)
    )

    assert null_day.height == 1
    assert null_day["frp_total"][0] is None
    assert null_day["is_frp_anomaly"][0] is False

def test_build_daily_anomalies_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        thermal_anomalies.build_daily_anomalies(
            tmp_path / "missing.parquet",
            tmp_path / "output.parquet",
        )

def test_calculate_iqr_limit_rejects_small_samples():
    values = pl.Series("frp", [1.0, 2.0, 3.0, 4.0])

    result = thermal_anomalies.calculate_iqr_limit(values)

    assert result is None
