import json

import polars as pl
import pytest
from shapely.geometry import Polygon

from src.processing import filter_misiones


@pytest.fixture
def province():
    # Polígono sintético: longitud y latitud entre 0 y 10.
    return Polygon([
        (0, 0),
        (10, 0),
        (10, 10),
        (0, 10),
        (0, 0),
    ])


@pytest.fixture
def setup_processing(monkeypatch, tmp_path, province):
    output_dir = tmp_path / "processed"

    monkeypatch.setattr(
        filter_misiones,
        "PROJECT_ROOT",
        tmp_path,
    )
    monkeypatch.setattr(
        filter_misiones,
        "OUTPUT_DIR",
        output_dir,
    )
    monkeypatch.setattr(
        filter_misiones,
        "load_province",
        lambda: province,
    )

    return output_dir


def create_csv(tmp_path, filename, rows):
    path = tmp_path / filename
    pl.DataFrame(rows).write_csv(path)
    return path


def make_detection(latitude, longitude):
    return {
        "latitude": latitude,
        "longitude": longitude,
        "acq_date": "2026-11-30",
        "acq_time": 1530,
        "satellite": "N",
        "instrument": "VIIRS",
    }


def test_process_files_filters_and_deduplicates(
    tmp_path,
    setup_processing,
):
    rows = [
        make_detection(5.0, 5.0),    # Dentro.
        make_detection(5.0, 5.0),    # Duplicada.
        make_detection(15.0, 5.0),   # Fuera.
        make_detection(0.0, 5.0),    # Sobre el límite.
    ]

    source_file = create_csv(
        tmp_path,
        "firms_viirs_noaa20_nrt_test.csv",
        rows,
    )

    output_file = filter_misiones.process_files([source_file])

    result = pl.read_parquet(output_file)

    assert result.height == 2
    assert set(result["latitude"].to_list()) == {0.0, 5.0}
    assert result["source"].unique().to_list() == [
        "VIIRS_NOAA20_NRT"
    ]
    assert result["source_file"].unique().to_list() == [
        source_file.name
    ]


def test_same_detection_from_different_sources_is_preserved(
    tmp_path,
    setup_processing,
):
    detection = make_detection(5.0, 5.0)

    noaa_file = create_csv(
        tmp_path,
        "firms_viirs_noaa20_nrt_test.csv",
        [detection],
    )

    modis_file = create_csv(
        tmp_path,
        "firms_modis_nrt_test.csv",
        [detection],
    )

    output_file = filter_misiones.process_files([
        noaa_file,
        modis_file,
    ])

    result = pl.read_parquet(output_file)

    assert result.height == 2
    assert set(result["source"].to_list()) == {
        "VIIRS_NOAA20_NRT",
        "MODIS_NRT",
    }


def test_process_files_without_inputs(
    setup_processing,
):
    with pytest.raises(
        RuntimeError,
        match="No se recibieron archivos",
    ):
        filter_misiones.process_files([])


def test_process_files_missing_file(
    tmp_path,
    setup_processing,
):
    missing_file = tmp_path / "firms_viirs_noaa20_nrt_missing.csv"

    with pytest.raises(FileNotFoundError):
        filter_misiones.process_files([missing_file])


def test_process_files_unknown_source(
    tmp_path,
    setup_processing,
):
    unknown_file = create_csv(
        tmp_path,
        "firms_unknown_sensor_test.csv",
        [make_detection(5.0, 5.0)],
    )

    with pytest.raises(
        ValueError,
        match="No se reconoce la fuente",
    ):
        filter_misiones.process_files([unknown_file])


def test_process_files_missing_columns(
    tmp_path,
    setup_processing,
):
    invalid_file = create_csv(
        tmp_path,
        "firms_viirs_noaa20_nrt_invalid.csv",
        [{"latitude": 5.0, "longitude": 5.0}],
    )

    with pytest.raises(
        RuntimeError,
        match="Faltan columnas",
    ):
        filter_misiones.process_files([invalid_file])


def test_load_province_from_geojson(
    monkeypatch,
    tmp_path,
):
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [0, 0],
                        [10, 0],
                        [10, 10],
                        [0, 10],
                        [0, 0],
                    ]],
                },
            }
        ],
    }

    reference_file = tmp_path / "province.geojson"
    reference_file.write_text(
        json.dumps(geojson),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        filter_misiones,
        "REFERENCE_FILE",
        reference_file,
    )

    result = filter_misiones.load_province()

    assert result.is_valid
    assert result.area == 100

def test_load_province_rejects_empty_geojson(tmp_path, monkeypatch):
    reference_file = tmp_path / "empty.geojson"

    with reference_file.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "type": "FeatureCollection",
                "features": [],
            },
            file,
        )

    monkeypatch.setattr(
        filter_misiones,
        "REFERENCE_FILE",
        reference_file,
    )

    with pytest.raises(
        RuntimeError,
        match="no contiene geometrías",
    ):
        filter_misiones.load_province()

def test_process_files_accepts_empty_source(
    tmp_path,
    setup_processing,
):
    empty_file = tmp_path / "firms_viirs_noaa20_nrt_empty.csv"
    empty_file.write_text(
        "latitude,longitude,acq_date,acq_time,satellite,instrument\n",
        encoding="utf-8",
    )

    populated_file = create_csv(
        tmp_path,
        "firms_viirs_noaa21_nrt_test.csv",
        [make_detection(5.0, 5.0)],
    )

    output_file = filter_misiones.process_files([
        empty_file,
        populated_file,
    ])

    result = pl.read_parquet(output_file)

    assert result.height == 1
    assert result["source"].to_list() == [
        "VIIRS_NOAA21_NRT"
    ]

def test_process_files_accepts_all_sources_empty(
    tmp_path,
    setup_processing,
):
    sources = [
        "viirs_noaa20_nrt",
        "viirs_noaa21_nrt",
        "modis_nrt",
    ]

    files = []

    for source in sources:
        empty_file = tmp_path / f"firms_{source}_empty.csv"

        empty_file.write_text(
            "latitude,longitude,acq_date,acq_time,satellite,instrument\n",
            encoding="utf-8",
        )

        files.append(empty_file)

    output_file = filter_misiones.process_files(files)

    result = pl.read_parquet(output_file)

    assert result.height == 0
    assert "latitude" in result.columns
    assert "longitude" in result.columns
    assert "source" in result.columns

@pytest.mark.parametrize(
    ("product", "expected_source"),
    [
        ("modis_sp", "MODIS_NRT"),
        ("modis_nrt", "MODIS_NRT"),
        ("viirs_noaa20_sp", "VIIRS_NOAA20_NRT"),
        ("viirs_noaa20_nrt", "VIIRS_NOAA20_NRT"),
        ("viirs_noaa21_sp", "VIIRS_NOAA21_NRT"),
        ("viirs_noaa21_nrt", "VIIRS_NOAA21_NRT"),
    ],
)
def test_process_files_normalizes_products(
    tmp_path,
    setup_processing,
    product,
    expected_source,
):
    source_file = create_csv(
        tmp_path,
        f"firms_{product}_test.csv",
        [make_detection(5.0, 5.0)],
    )

    output_file = filter_misiones.process_files([source_file])
    result = pl.read_parquet(output_file)

    assert result.height == 1
    assert result["source"].to_list() == [expected_source]
    assert result["source_file"].to_list() == [source_file.name]
