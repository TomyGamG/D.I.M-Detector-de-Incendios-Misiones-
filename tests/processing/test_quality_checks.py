import polars as pl
import pytest
from shapely.geometry import Polygon

from src.processing import quality_checks


@pytest.fixture
def province():
    return Polygon([
        (0, 0),
        (10, 0),
        (10, 10),
        (0, 10),
        (0, 0),
    ])


@pytest.fixture
def setup_quality(monkeypatch, tmp_path, province):
    monkeypatch.setattr(
        quality_checks,
        "load_province",
        lambda: province,
    )

    return tmp_path


def make_detection(**overrides):
    detection = {
        "latitude": 5.0,
        "longitude": 5.0,
        "acq_date": "2026-11-30",
        "source": "VIIRS_NOAA20_NRT",
        "frp": 12.5,
        "acq_time": 1530,
        "satellite": "N",
        "instrument": "VIIRS",
    }

    detection.update(overrides)
    return detection


def create_parquet(tmp_path, filename, rows):
    path = tmp_path / filename
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_check_quality_success(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "valid.parquet",
        [
            make_detection(),
            make_detection(latitude=6.0, longitude=6.0),
        ],
    )

    result = quality_checks.check_quality(input_file)

    assert result["status"] == "approved"
    assert result["records_analyzed"] == 2
    assert result["errors"] == 0
    assert result["warnings"] == 0


def test_check_quality_missing_file(tmp_path, setup_quality):
    input_file = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError):
        quality_checks.check_quality(input_file)


def test_check_quality_missing_columns(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "invalid_columns.parquet",
        [{"latitude": 5.0}],
    )

    with pytest.raises(RuntimeError, match="Faltan columnas"):
        quality_checks.check_quality(input_file)


def test_check_quality_empty_file(tmp_path, setup_quality):
    empty_df = pl.DataFrame(
        schema={
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "acq_date": pl.String,
            "source": pl.String,
            "acq_time": pl.Int64,
            "satellite": pl.String,
            "instrument": pl.String,
            "frp": pl.Float64,
        }
    )

    input_file = tmp_path / "empty.parquet"
    empty_df.write_parquet(input_file)

    with pytest.raises(RuntimeError, match="no contiene detecciones"):
        quality_checks.check_quality(input_file)


def test_check_quality_invalid_coordinates(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "invalid_coordinates.parquet",
        [make_detection(latitude=91.0)],
    )

    with pytest.raises(RuntimeError, match="error"):
        quality_checks.check_quality(input_file)


def test_check_quality_detection_outside_province(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "outside.parquet",
        [make_detection(latitude=15.0, longitude=5.0)],
    )

    with pytest.raises(RuntimeError, match="error"):
        quality_checks.check_quality(input_file)


def test_check_quality_invalid_dates(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "invalid_dates.parquet",
        [make_detection(acq_date="fecha-invalida")],
    )

    with pytest.raises(RuntimeError, match="error"):
        quality_checks.check_quality(input_file)


def test_check_quality_negative_frp(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "negative_frp.parquet",
        [make_detection(frp=-5.0)],
    )

    with pytest.raises(RuntimeError, match="error"):
        quality_checks.check_quality(input_file)


def test_check_quality_non_finite_frp(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "non_finite_frp.parquet",
        [make_detection(frp=float("inf"))],
    )

    with pytest.raises(RuntimeError, match="error"):
        quality_checks.check_quality(input_file)


def test_check_quality_null_frp_generates_warning(tmp_path, setup_quality):
    input_file = create_parquet(
        tmp_path,
        "null_frp.parquet",
        [make_detection(frp=None)],
    )

    result = quality_checks.check_quality(input_file)

    assert result["status"] == "approved"
    assert result["errors"] == 0
    assert result["warnings"] == 1


def test_check_quality_missing_frp_generates_warning(tmp_path, setup_quality):
    detection = make_detection()
    detection.pop("frp")

    input_file = create_parquet(
        tmp_path,
        "missing_frp.parquet",
        [detection],
    )

    result = quality_checks.check_quality(input_file)

    assert result["status"] == "approved"
    assert result["errors"] == 0
    assert result["warnings"] == 1


def test_check_quality_detects_duplicates(tmp_path, setup_quality):
    detection = make_detection()

    input_file = create_parquet(
        tmp_path,
        "duplicates.parquet",
        [detection, detection],
    )

    with pytest.raises(RuntimeError, match="error"):
        quality_checks.check_quality(input_file)


def test_check_quality_missing_curation_column(tmp_path, setup_quality):
    detection = make_detection()
    detection.pop("satellite")

    input_file = create_parquet(
        tmp_path,
        "missing_satellite.parquet",
        [detection],
    )

    with pytest.raises(
        RuntimeError,
        match="satellite",
    ):
        quality_checks.check_quality(input_file)
