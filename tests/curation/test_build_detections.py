
from datetime import date

import polars as pl
import pytest

from src.curation import build_detections


def make_detection(**overrides):
    detection = {
        "latitude": -27.3621,
        "longitude": -55.8961,
        "acq_date": "2026-11-30",
        "acq_time": 1530,
        "satellite": "N",
        "instrument": "VIIRS",
        "source": "VIIRS_NOAA20_NRT",
        "frp": 12.5,
    }

    detection.update(overrides)
    return detection


def create_parquet(tmp_path, filename, rows):
    path = tmp_path / filename
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_generate_detection_id_is_deterministic():
    detection = {
        "latitude": -27.3621,
        "longitude": -55.8961,
        "acquisition_date": date(2026, 11, 30),
        "acq_time": 1530,
        "satellite": "N",
        "instrument": "VIIRS",
        "source": "VIIRS_NOAA20_NRT",
    }

    first_id = build_detections.generate_detection_id(detection)
    second_id = build_detections.generate_detection_id(detection)

    assert first_id == second_id
    assert len(first_id) == 64
    assert all(char in "0123456789abcdef" for char in first_id)


def test_generate_detection_id_changes_with_source():
    detection = {
        "latitude": -27.3621,
        "longitude": -55.8961,
        "acquisition_date": date(2026, 11, 30),
        "acq_time": 1530,
        "satellite": "N",
        "instrument": "VIIRS",
        "source": "VIIRS_NOAA20_NRT",
    }

    first_id = build_detections.generate_detection_id(detection)

    detection["source"] = "VIIRS_NOAA21_NRT"

    second_id = build_detections.generate_detection_id(detection)

    assert first_id != second_id


def test_generate_detection_id_rejects_invalid_coordinates():
    detection = {
        "latitude": float("nan"),
        "longitude": -55.8961,
        "acquisition_date": date(2026, 11, 30),
        "acq_time": 1530,
        "satellite": "N",
        "instrument": "VIIRS",
        "source": "VIIRS_NOAA20_NRT",
    }

    with pytest.raises(ValueError, match="Coordenadas inválidas"):
        build_detections.generate_detection_id(detection)


def test_build_detections_normalizes_numeric_columns(tmp_path):
    detection = make_detection(
        frp="12.5",
        brightness="320.1",
        bright_t31="290.2",
        bright_ti4="310.3",
        bright_ti5="300.4",
        scan="0.4",
        track="0.5",
    )

    input_file = create_parquet(
        tmp_path,
        "input.parquet",
        [detection],
    )

    output_file = tmp_path / "curated" / "detecciones.parquet"

    build_detections.build_detections(
        input_file,
        output_file,
        incremental=False,
    )

    result = pl.read_parquet(output_file)

    numeric_columns = [
        "frp",
        "brightness",
        "bright_t31",
        "bright_ti4",
        "bright_ti5",
        "scan",
        "track",
    ]

    for column in numeric_columns:
        assert result.schema[column] == pl.Float64

    assert result["frp"][0] == 12.5


def test_build_detections_creates_curated_file(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "input.parquet",
        [make_detection()],
    )

    output_file = tmp_path / "curated" / "detecciones.parquet"

    result = build_detections.build_detections(
        input_file=input_file,
        output_file=output_file,
        incremental=False,
    )

    assert result == output_file
    assert output_file.exists()

    curated = pl.read_parquet(output_file)

    assert curated.height == 1
    assert "detection_id" in curated.columns
    assert curated["detection_id"][0] is not None
    assert curated["acquisition_date"][0] == date(2026, 11, 30)


def test_build_detections_incremental_adds_new_records(tmp_path):
    output_file = tmp_path / "curated" / "detecciones.parquet"

    first_input = create_parquet(
        tmp_path,
        "first.parquet",
        [make_detection()],
    )

    second_input = create_parquet(
        tmp_path,
        "second.parquet",
        [
            make_detection(
                latitude=-26.5,
                longitude=-54.5,
                acq_time=1600,
            )
        ],
    )

    build_detections.build_detections(
        first_input,
        output_file,
        incremental=False,
    )

    build_detections.build_detections(
        second_input,
        output_file,
        incremental=True,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 2
    assert result["detection_id"].n_unique() == 2


def test_build_detections_incremental_avoids_duplicates(tmp_path):
    output_file = tmp_path / "curated" / "detecciones.parquet"

    first_input = create_parquet(
        tmp_path,
        "first.parquet",
        [make_detection()],
    )

    second_input = create_parquet(
        tmp_path,
        "second.parquet",
        [make_detection()],
    )

    build_detections.build_detections(
        first_input,
        output_file,
        incremental=False,
    )

    build_detections.build_detections(
        second_input,
        output_file,
        incremental=True,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 1
    assert result["detection_id"].n_unique() == 1


def test_build_detections_incremental_keeps_latest_record(tmp_path):
    output_file = tmp_path / "curated" / "detecciones.parquet"

    first_input = create_parquet(
        tmp_path,
        "first.parquet",
        [make_detection(frp=10.0)],
    )

    second_input = create_parquet(
        tmp_path,
        "second.parquet",
        [make_detection(frp=25.0)],
    )

    build_detections.build_detections(
        first_input,
        output_file,
        incremental=False,
    )

    build_detections.build_detections(
        second_input,
        output_file,
        incremental=True,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 1
    assert result["frp"][0] == 25.0


def test_build_detections_non_incremental_replaces_history(tmp_path):
    output_file = tmp_path / "curated" / "detecciones.parquet"

    first_input = create_parquet(
        tmp_path,
        "first.parquet",
        [make_detection()],
    )

    second_input = create_parquet(
        tmp_path,
        "second.parquet",
        [
            make_detection(
                latitude=-26.0,
                longitude=-54.0,
                acq_time=1700,
            )
        ],
    )

    build_detections.build_detections(
        first_input,
        output_file,
        incremental=False,
    )

    build_detections.build_detections(
        second_input,
        output_file,
        incremental=False,
    )

    result = pl.read_parquet(output_file)

    assert result.height == 1
    assert result["latitude"][0] == -26.0


def test_build_detections_rejects_invalid_historical_ids(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "input.parquet",
        [make_detection()],
    )

    output_file = tmp_path / "detecciones.parquet"

    historical = pl.DataFrame({
        "detection_id": ["invalid-id"],
    })

    historical.write_parquet(output_file)

    original_content = pl.read_parquet(output_file)

    with pytest.raises(RuntimeError, match="IDs incompatibles"):
        build_detections.build_detections(
            input_file,
            output_file,
            incremental=True,
        )

    # El histórico original debe permanecer intacto.
    after_error = pl.read_parquet(output_file)

    assert after_error.equals(original_content)


def test_build_detections_rejects_missing_input(tmp_path):
    input_file = tmp_path / "missing.parquet"
    output_file = tmp_path / "output.parquet"

    with pytest.raises(FileNotFoundError):
        build_detections.build_detections(
            input_file,
            output_file,
        )


def test_build_detections_rejects_empty_input(tmp_path):
    empty_df = pl.DataFrame(
        schema={
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "acq_date": pl.String,
            "acq_time": pl.Int64,
            "satellite": pl.String,
            "instrument": pl.String,
            "source": pl.String,
        }
    )

    input_file = tmp_path / "empty.parquet"
    empty_df.write_parquet(input_file)

    with pytest.raises(RuntimeError, match="No hay detecciones"):
        build_detections.build_detections(
            input_file,
            tmp_path / "output.parquet",
        )


def test_build_detections_rejects_missing_columns(tmp_path):
    input_file = create_parquet(
        tmp_path,
        "invalid.parquet",
        [{"latitude": -27.0, "longitude": -55.0}],
    )

    with pytest.raises(RuntimeError, match="Faltan columnas"):
        build_detections.build_detections(
            input_file,
            tmp_path / "output.parquet",
        )

def test_build_detections_preserves_history_when_write_fails(
    tmp_path,
    monkeypatch,
):
    input_file = create_parquet(
        tmp_path,
        "input.parquet",
        [
            make_detection(
                latitude=-26.5,
                longitude=-54.5,
                acq_time=1600,
            )
        ],
    )

    output_file = tmp_path / "curated" / "detecciones.parquet"
    output_file.parent.mkdir(parents=True)

    # Crear un histórico válido antes de simular el fallo.
    historical_file = create_parquet(
        tmp_path,
        "historical.parquet",
        [make_detection()],
    )

    build_detections.build_detections(
        historical_file,
        output_file,
        incremental=False,
    )

    original_content = pl.read_parquet(output_file)

    def fail_write(self, file, *args, **kwargs):
        raise OSError("Error simulado de escritura")

    monkeypatch.setattr(
        pl.DataFrame,
        "write_parquet",
        fail_write,
    )

    with pytest.raises(OSError, match="Error simulado"):
        build_detections.build_detections(
            input_file,
            output_file,
            incremental=True,
        )

    # El histórico anterior debe seguir intacto.
    after_error = pl.read_parquet(output_file)

    assert after_error.equals(original_content)

    # No debe quedar el archivo temporal.
    temporary_file = output_file.with_name(
        f".{output_file.stem}.tmp.parquet"
    )

    assert not temporary_file.exists()
