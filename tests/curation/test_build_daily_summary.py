
from datetime import date

import polars as pl
import pytest

from src.curation import build_daily_summary


def make_detection(acquisition_date, instrument, frp):
    return {
        "acquisition_date": acquisition_date,
        "instrument": instrument,
        "frp": frp,
    }


def create_parquet(tmp_path, filename, rows):
    path = tmp_path / filename
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_build_daily_summary_calculates_daily_metrics(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        [
            make_detection(date(2026, 11, 29), "VIIRS", 10.0),
            make_detection(date(2026, 11, 29), "VIIRS", 20.0),
            make_detection(date(2026, 11, 29), "MODIS", 30.0),
            make_detection(date(2026, 11, 30), "MODIS", 40.0),
        ],
    )

    output_file = tmp_path / "summary" / "daily.parquet"

    result = build_daily_summary.build_daily_summary(
        input_file,
        output_file,
    )

    assert result == output_file
    assert output_file.exists()

    summary = pl.read_parquet(output_file).sort("date")

    assert summary.height == 2

    first_day = summary.row(0, named=True)

    assert first_day["date"] == date(2026, 11, 29)
    assert first_day["total_detections"] == 3
    assert first_day["modis_detections"] == 1
    assert first_day["viirs_detections"] == 2
    assert first_day["frp_observations"] == 3
    assert first_day["average_frp"] == pytest.approx(20.0)
    assert first_day["max_frp"] == pytest.approx(30.0)

    second_day = summary.row(1, named=True)

    assert second_day["date"] == date(2026, 11, 30)
    assert second_day["total_detections"] == 1
    assert second_day["average_frp"] == pytest.approx(40.0)


def test_build_daily_summary_calculates_instrument_metrics(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        [
            make_detection(date(2026, 11, 30), "VIIRS", 10.0),
            make_detection(date(2026, 11, 30), "VIIRS", 30.0),
            make_detection(date(2026, 11, 30), "MODIS", 20.0),
            make_detection(date(2026, 11, 30), "MODIS", 40.0),
        ],
    )

    output_file = tmp_path / "daily.parquet"

    build_daily_summary.build_daily_summary(
        input_file,
        output_file,
    )

    summary = pl.read_parquet(output_file)
    row = summary.row(0, named=True)

    assert row["modis_detections"] == 2
    assert row["viirs_detections"] == 2

    assert row["modis_frp_observations"] == 2
    assert row["modis_average_frp"] == pytest.approx(30.0)
    assert row["modis_max_frp"] == pytest.approx(40.0)

    assert row["viirs_frp_observations"] == 2
    assert row["viirs_average_frp"] == pytest.approx(20.0)
    assert row["viirs_max_frp"] == pytest.approx(30.0)


def test_build_daily_summary_handles_null_frp(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        [
            make_detection(date(2026, 11, 30), "VIIRS", 10.0),
            make_detection(date(2026, 11, 30), "VIIRS", None),
            make_detection(date(2026, 11, 30), "MODIS", 30.0),
        ],
    )

    output_file = tmp_path / "daily.parquet"

    build_daily_summary.build_daily_summary(
        input_file,
        output_file,
    )

    summary = pl.read_parquet(output_file)
    row = summary.row(0, named=True)

    assert row["total_detections"] == 3
    assert row["frp_observations"] == 2
    assert row["average_frp"] == pytest.approx(20.0)

    assert row["viirs_detections"] == 2
    assert row["viirs_frp_observations"] == 1
    assert row["viirs_average_frp"] == pytest.approx(10.0)


def test_build_daily_summary_orders_dates(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        [
            make_detection(date(2026, 11, 30), "VIIRS", 10.0),
            make_detection(date(2026, 11, 28), "MODIS", 20.0),
            make_detection(date(2026, 11, 29), "VIIRS", 30.0),
        ],
    )

    output_file = tmp_path / "daily.parquet"

    build_daily_summary.build_daily_summary(
        input_file,
        output_file,
    )

    summary = pl.read_parquet(output_file)

    assert summary["date"].to_list() == [
        date(2026, 11, 28),
        date(2026, 11, 29),
        date(2026, 11, 30),
    ]


def test_build_daily_summary_rejects_missing_input(tmp_path):
    input_file = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError):
        build_daily_summary.build_daily_summary(
            input_file,
            tmp_path / "daily.parquet",
        )


def test_build_daily_summary_rejects_empty_result(tmp_path):
    empty_df = pl.DataFrame(
        schema={
            "acquisition_date": pl.Date,
            "instrument": pl.String,
            "frp": pl.Float64,
        }
    )

    input_file = tmp_path / "empty.parquet"
    empty_df.write_parquet(input_file)

    with pytest.raises(RuntimeError, match="resumen diario se generó vacío"):
        build_daily_summary.build_daily_summary(
            input_file,
            tmp_path / "daily.parquet",
        )
