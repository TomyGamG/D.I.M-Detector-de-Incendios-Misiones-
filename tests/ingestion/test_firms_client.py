import requests
import pytest

from src.ingestion import firms_client
from datetime import datetime, timezone

CSV_CONTENT = (
    b"latitude,longitude,acq_date,frp\n"
    b"-27.36,-55.90,2026-11-30,12.5\n"
    b"-26.50,-54.80,2026-11-30,8.2\n"
)


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


def configure_test_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(
        firms_client,
        "PROJECT_ROOT",
        tmp_path,
    )
    monkeypatch.setattr(
        firms_client,
        "MAP_KEY",
        "fake_test_key",
    )
    monkeypatch.setattr(
        firms_client,
        "SOURCES",
        [
            "VIIRS_NOAA20_NRT",
            "VIIRS_NOAA21_NRT",
            "MODIS_NRT",
        ],
    )


def test_download_latest_success(monkeypatch, tmp_path):
    configure_test_environment(monkeypatch, tmp_path)

    calls = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return FakeResponse(CSV_CONTENT)

    monkeypatch.setattr(
        firms_client.requests,
        "get",
        fake_get,
    )

    result = firms_client.download_latest()

    assert len(calls) == 3
    assert result["total_records"] == 6
    assert len(result["files"]) == 3
    assert len(result["sources"]) == 3

    for source_result in result["sources"]:
        assert source_result["records_downloaded"] == 2
        assert source_result["bytes_downloaded"] == len(CSV_CONTENT)

        saved_file = tmp_path / source_result["file"]

        assert saved_file.exists()
        assert saved_file.read_bytes() == CSV_CONTENT


def test_download_latest_without_api_key(monkeypatch, tmp_path):
    monkeypatch.setattr(
        firms_client,
        "PROJECT_ROOT",
        tmp_path,
    )
    monkeypatch.setattr(
        firms_client,
        "MAP_KEY",
        None,
    )

    def unexpected_request(*args, **kwargs):
        pytest.fail("No debería realizarse una solicitud HTTP.")

    monkeypatch.setattr(
        firms_client.requests,
        "get",
        unexpected_request,
    )

    with pytest.raises(RuntimeError, match="FIRMS_MAP_KEY"):
        firms_client.download_latest()


def test_download_latest_http_error(monkeypatch, tmp_path):
    configure_test_environment(monkeypatch, tmp_path)

    monkeypatch.setattr(
        firms_client,
        "SOURCES",
        ["VIIRS_NOAA20_NRT"],
    )

    def fake_get(url, timeout):
        raise requests.Timeout("Connection timed out")

    monkeypatch.setattr(
        firms_client.requests,
        "get",
        fake_get,
    )

    with pytest.raises(
        RuntimeError,
        match="No se pudo descargar la fuente VIIRS_NOAA20_NRT",
    ):
        firms_client.download_latest()


def test_download_latest_missing_columns(monkeypatch, tmp_path):
    configure_test_environment(monkeypatch, tmp_path)

    monkeypatch.setattr(
        firms_client,
        "SOURCES",
        ["VIIRS_NOAA20_NRT"],
    )

    invalid_csv = b"foo,bar\n1,2\n"

    monkeypatch.setattr(
        firms_client.requests,
        "get",
        lambda url, timeout: FakeResponse(invalid_csv),
    )

    with pytest.raises(
        RuntimeError,
        match="no contiene las columnas esperadas",
    ):
        firms_client.download_latest()

    raw_dir = tmp_path / "data" / "raw"

    assert not list(raw_dir.glob("*.csv"))

def test_download_latest_generates_unique_filenames(
    monkeypatch,
    tmp_path,
):
    configure_test_environment(monkeypatch, tmp_path)

    # Simular que ambas ejecuciones ocurren exactamente
    # en el mismo instante.
    class FixedDateTime:
        @staticmethod
        def now(tz=None):
            return datetime(
                2026, 11, 30, 20, 49, 0,
                tzinfo=timezone.utc,
            )

    monkeypatch.setattr(
        firms_client,
        "datetime",
        FixedDateTime,
    )

    monkeypatch.setattr(
        firms_client.requests,
        "get",
        lambda url, timeout: FakeResponse(CSV_CONTENT),
    )

    first_result = firms_client.download_latest()
    second_result = firms_client.download_latest()

    all_files = (
        first_result["files"]
        + second_result["files"]
    )

    # Cada descarga debe conservar sus propios archivos.
    assert len(all_files) == 6
    assert len(set(all_files)) == 6

    for relative_path in all_files:
        saved_file = tmp_path / relative_path
        assert saved_file.exists()
        assert saved_file.read_bytes() == CSV_CONTENT

def test_download_latest_uses_temporary_file(
    monkeypatch,
    tmp_path,
):
    configure_test_environment(monkeypatch, tmp_path)

    monkeypatch.setattr(
        firms_client,
        "SOURCES",
        ["VIIRS_NOAA20_NRT"],
    )

    monkeypatch.setattr(
        firms_client.requests,
        "get",
        lambda url, timeout: FakeResponse(CSV_CONTENT),
    )

    def fail_temporary_write(path, content):
        # La escritura debe realizarse en un archivo temporal.
        assert path.name.startswith(".")
        assert path.name.endswith(".tmp")

        raise OSError("Simulated disk write failure")

    monkeypatch.setattr(
        firms_client.Path,
        "write_bytes",
        fail_temporary_write,
    )

    with pytest.raises(OSError, match="Simulated disk write failure"):
        firms_client.download_latest()

    raw_dir = tmp_path / "data" / "raw"

    assert not list(raw_dir.glob("*.csv"))
    assert not list(raw_dir.glob("*.tmp"))

def test_download_latest_accepts_empty_csv(
    monkeypatch,
    tmp_path,
):
    configure_test_environment(monkeypatch, tmp_path)

    monkeypatch.setattr(
        firms_client,
        "SOURCES",
        ["VIIRS_NOAA20_NRT"],
    )

    empty_csv = b"latitude,longitude,acq_date,frp\n"

    monkeypatch.setattr(
        firms_client.requests,
        "get",
        lambda url, timeout: FakeResponse(empty_csv),
    )

    result = firms_client.download_latest()

    assert result["total_records"] == 0
    assert result["sources"][0]["records_downloaded"] == 0
    assert len(result["files"]) == 1

    saved_file = tmp_path / result["files"][0]

    assert saved_file.exists()
    assert saved_file.read_bytes() == empty_csv
