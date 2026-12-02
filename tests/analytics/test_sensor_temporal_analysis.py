from datetime import date

import polars as pl
import pytest

from src.analytics import sensor_temporal_analysis


def create_parquet(tmp_path, filename, rows):
    path = tmp_path / filename
    pl.DataFrame(rows).write_parquet(path)
    return path


def make_detection(
    source,
    acquisition_date,
    instrument,
    satellite,
    frp,
):
    return {
        "source": source,
        "acquisition_date": acquisition_date,
        "instrument": instrument,
        "satellite": satellite,
        "frp": frp,
    }


def make_sample_rows():
    return [
        make_detection("MODIS_NRT", date(2026, 11, 25), "MODIS", "Aqua", 10.0),
        make_detection("MODIS_NRT", date(2026, 11, 25), "MODIS", "Aqua", 20.0),
        make_detection("MODIS_NRT", date(2026, 11, 26), "MODIS", "Terra", 30.0),
        make_detection("VIIRS_NOAA20_NRT", date(2026, 11, 25), "VIIRS", "N20", 5.0),
        make_detection("VIIRS_NOAA20_NRT", date(2026, 11, 26), "VIIRS", "N20", 15.0),
        make_detection("VIIRS_NOAA21_NRT", date(2026, 11, 26), "VIIRS", "N21", 8.0),
    ]


def test_build_sensor_summary_groups_by_source(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        make_sample_rows(),
    )

    output_file = tmp_path / "sensor_summary.parquet"

    detections = sensor_temporal_analysis._load_detections(input_file)

    sensor_temporal_analysis.build_sensor_summary(
        detections,
        output_file,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 3

    modis = result.filter(
        pl.col("source") == "MODIS_NRT"
    ).row(0, named=True)

    assert modis["detection_count"] == 3
    assert modis["active_days"] == 2
    assert modis["first_date"] == date(2026, 11, 25)
    assert modis["last_date"] == date(2026, 11, 26)
    assert modis["frp_observations"] == 3
    assert modis["frp_mean"] == pytest.approx(20.0)
    assert modis["frp_median"] == pytest.approx(20.0)
    assert modis["frp_max"] == pytest.approx(30.0)


def test_build_daily_sensor_metrics_groups_by_date_and_source(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        make_sample_rows(),
    )

    output_file = tmp_path / "daily_sensor_metrics.parquet"

    detections = sensor_temporal_analysis._load_detections(input_file)

    sensor_temporal_analysis.build_daily_sensor_metrics(
        detections,
        output_file,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 5

    modis_day = result.filter(
        (pl.col("source") == "MODIS_NRT")
        & (pl.col("acquisition_date") == date(2026, 11, 25))
    ).row(0, named=True)

    assert modis_day["detection_count"] == 2
    assert modis_day["frp_observations"] == 2
    assert modis_day["frp_mean"] == pytest.approx(15.0)
    assert modis_day["frp_median"] == pytest.approx(15.0)
    assert modis_day["frp_max"] == pytest.approx(20.0)


def test_build_platform_summary_groups_by_instrument_and_satellite(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        make_sample_rows(),
    )

    output_file = tmp_path / "platform_summary.parquet"

    detections = sensor_temporal_analysis._load_detections(input_file)

    sensor_temporal_analysis.build_platform_summary(
        detections,
        output_file,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 4

    aqua = result.filter(
        (pl.col("instrument") == "MODIS")
        & (pl.col("satellite") == "Aqua")
    ).row(0, named=True)

    assert aqua["detection_count"] == 2
    assert aqua["active_days"] == 1
    assert aqua["frp_mean"] == pytest.approx(15.0)
    assert aqua["frp_max"] == pytest.approx(20.0)


def test_sensor_analysis_preserves_null_frp(tmp_path):
    rows = make_sample_rows()
    rows.append(
        make_detection(
            "MODIS_NRT",
            date(2026, 11, 27),
            "MODIS",
            "Aqua",
            None,
        )
    )

    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        rows,
    )

    outputs = sensor_temporal_analysis.build_sensor_temporal_analysis(
        input_file,
        tmp_path / "output",
    )

    summary = pl.read_parquet(outputs[0])

    modis = summary.filter(
        pl.col("source") == "MODIS_NRT"
    ).row(0, named=True)

    assert modis["detection_count"] == 4
    assert modis["frp_observations"] == 3
    assert modis["frp_mean"] == pytest.approx(20.0)


def test_sensor_analysis_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        sensor_temporal_analysis.build_sensor_temporal_analysis(
            tmp_path / "missing.parquet",
            tmp_path / "output",
        )


def test_sensor_analysis_rejects_empty_input(tmp_path):
    input_file = tmp_path / "empty.parquet"

    pl.DataFrame(
        schema={
            "acquisition_date": pl.Date,
            "source": pl.String,
            "instrument": pl.String,
            "satellite": pl.String,
            "frp": pl.Float64,
        }
    ).write_parquet(input_file)

    with pytest.raises(RuntimeError, match="vacío"):
        sensor_temporal_analysis.build_sensor_temporal_analysis(
            input_file,
            tmp_path / "output",
        )


def test_sensor_analysis_rejects_missing_columns(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        [
            {
                "source": "MODIS_NRT",
                "acquisition_date": date(2026, 11, 25),
                "frp": 10.0,
            }
        ],
    )

    with pytest.raises(ValueError, match="Faltan columnas"):
        sensor_temporal_analysis.build_sensor_temporal_analysis(
            input_file,
            tmp_path / "output",
        )


def test_sensor_analysis_rejects_null_grouping_columns(tmp_path):
    rows = make_sample_rows()
    rows[0]["satellite"] = None

    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        rows,
    )

    with pytest.raises(ValueError, match="valores nulos"):
        sensor_temporal_analysis.build_sensor_temporal_analysis(
            input_file,
            tmp_path / "output",
        )


def test_sensor_analysis_generates_three_outputs(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "detections.parquet",
        make_sample_rows(),
    )

    output_dir = tmp_path / "gold"

    outputs = sensor_temporal_analysis.build_sensor_temporal_analysis(
        input_file,
        output_dir,
    )

    assert len(outputs) == 3

    assert outputs[0].name == "sensor_summary.parquet"
    assert outputs[1].name == "daily_sensor_metrics.parquet"
    assert outputs[2].name == "platform_summary.parquet"

    assert all(path.exists() for path in outputs)

    summary = pl.read_parquet(outputs[0])
    daily = pl.read_parquet(outputs[1])

    assert summary["detection_count"].sum() == 6
    assert daily["detection_count"].sum() == 6
