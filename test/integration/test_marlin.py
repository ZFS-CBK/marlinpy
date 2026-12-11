"""End-to-end tests of the marlin() procedure on a real flare (2024-11-06).

The tests need the internet: the pixel data come from the STIX data center and
the instrument response from the MARLIN server. They test the installed
package, not the source tree, so they can be run against a freshly built wheel.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import marlinpy
from marlinpy import location
from marlinpy.core import cpu
from marlinpy.transmission import MarlinTransmission, TransmissionRegistry

PIXEL_DATA_URL = "https://datacenter.stix.i4ds.net/download/fits/408503"
PIXEL_DATA_NAME = "solo_L1_stix-sci-xray-cpd_20241106T131752-20241106T135722_V02_2411061335-51051.fits"

PIXEL_DATA_REQUEST_ID = 2411061335

FLARE_TIME_RANGE = ("2024-11-06T13:37:00", "2024-11-06T13:38:00")
FLARE_ENERGY_RANGE = (25, 70)
FLARE_ENERGY_BANDS = [(6, 10), (10, 15), (15, 25), (25, 70)]
FLARE_CENTER = (-120, -430)
IMAGE_SIZE_ARCSEC = 80

# A view 80" wide gives 81 pixels of 1": the pixel at the centre is included.
EXPECTED_IMAGE_SIZE_PX = 81

# Different kernels, or batched and single runs, sum in a different order.
AGREEMENT_RTOL = 1e-6


@pytest.fixture(scope="session")
def pixel_data_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Downloads the pixel data of the sample flare once per test session.

    Args:
        tmp_path_factory: Pytest factory of temporary directories.

    Returns:
        Path to the downloaded FITS file.
    """
    path = tmp_path_factory.mktemp("pixel_data") / PIXEL_DATA_NAME
    urllib.request.urlretrieve(PIXEL_DATA_URL, path)
    return path


def reconstruct_flare(
    pixel_data_file: Path,
    output_name: str | list[str],
    energy_range: tuple | list[tuple] = FLARE_ENERGY_RANGE,
):
    """Reconstructs the sample flare with the default settings.

    Args:
        pixel_data_file: FITS file with the pixel data of the flare.
        output_name: Name of the output files, written to the current directory.
            A list of names reconstructs one image per name.
        energy_range: Energy range in keV, or a list of them (one per image).

    Returns:
        Tuple of the image and its FITS header, or a list of such tuples if any
        of the arguments was a list.
    """
    return marlinpy.marlin(
        filename=str(pixel_data_file),
        time_range=FLARE_TIME_RANGE,
        energy_range=energy_range,
        center=FLARE_CENTER,
        size=IMAGE_SIZE_ARCSEC,
        output=output_name,
    )


def use_kernel(monkeypatch: pytest.MonkeyPatch, kernel_name: str) -> None:
    """Makes marlin() use the chosen kernel.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        kernel_name: "c" for the compiled kernel (fails if it cannot be loaded),
            "python" for the Python kernel.
    """
    kernel = cpu.FastLib() if kernel_name == "c" else cpu._python_kernel
    monkeypatch.setattr(cpu, "_load_cpu_kernel", lambda: kernel)


def test_reconstruction_gives_sensible_image_and_files(
    pixel_data_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The image is finite and positive with a bright source, and files are written."""
    monkeypatch.chdir(tmp_path)

    image, hdr = reconstruct_flare(pixel_data_file, "flare")

    assert image.shape == (EXPECTED_IMAGE_SIZE_PX, EXPECTED_IMAGE_SIZE_PX)
    assert np.all(np.isfinite(image))
    assert np.all(image >= 0)
    assert image.max() > 10 * np.median(image)

    assert (tmp_path / "flare_preview.png").is_file()
    with fits.open(tmp_path / "flare_out.fits") as written:
        np.testing.assert_array_equal(written[0].data, image)
        assert written[0].header["NAXIS1"] == EXPECTED_IMAGE_SIZE_PX


def test_c_kernel_is_available_and_matches_python_kernel(
    pixel_data_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The compiled kernel loads, and gives the same image as the Python kernel."""
    monkeypatch.chdir(tmp_path)

    images = {}
    for kernel_name in ["c", "python"]:
        use_kernel(monkeypatch, kernel_name)
        images[kernel_name], _ = reconstruct_flare(pixel_data_file, kernel_name)

    np.testing.assert_allclose(
        images["c"],
        images["python"],
        rtol=AGREEMENT_RTOL,
        atol=AGREEMENT_RTOL * images["python"].max(),
    )


@pytest.mark.parametrize("kernel_name", ["c", "python"])
def test_batch_of_images_matches_single_images(
    pixel_data_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kernel_name: str,
):
    """Four images reconstructed in one call equal the four reconstructed one by one."""
    monkeypatch.chdir(tmp_path)
    use_kernel(monkeypatch, kernel_name)
    batch_names = [f"batch_{i}" for i in range(len(FLARE_ENERGY_BANDS))]

    batch = reconstruct_flare(pixel_data_file, batch_names, FLARE_ENERGY_BANDS)

    assert len(batch) == len(FLARE_ENERGY_BANDS)
    for index, (energy_range, (batch_image, _)) in enumerate(
        zip(FLARE_ENERGY_BANDS, batch)
    ):
        single_image, _ = reconstruct_flare(
            pixel_data_file, f"single_{index}", energy_range
        )
        assert np.all(np.isfinite(batch_image))
        np.testing.assert_allclose(
            batch_image,
            single_image,
            rtol=AGREEMENT_RTOL,
            atol=AGREEMENT_RTOL * single_image.max(),
        )


def test_flare_location_finds_a_point_source(monkeypatch: pytest.MonkeyPatch):
    """A source of a made-up response is found at the right x and y. No download."""
    info = TransmissionRegistry.by_name(location.LOCATION_TRANSMISSION)
    response = np.random.default_rng(seed=0).random((360, 8, 8))
    made_up = MarlinTransmission(
        trans=response,
        weights=response,
        x_limits_px=info.x_limits_px,
        y_limits_px=info.y_limits_px,
        info=info,
    )
    monkeypatch.setattr(location, "load_transmission", lambda *args: made_up)

    # different row and column, so that swapped axes are noticed
    row, column = 2, 5
    counts = marlinpy.select_transmission(made_up).trans[:, row, column].copy()

    x, y = location.locate_flare(counts, marlinpy.utils.DEFAULT_PIXEL_ROWS, None)

    assert x == (column + info.y_limits_px[0]) * info.scale
    assert y == (row + info.x_limits_px[0]) * info.scale


def test_pixel_data_is_downloaded_by_request_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Without a file name, the file with the given request ID is fetched."""
    monkeypatch.chdir(tmp_path)

    _, hdr = marlinpy.marlin(
        time_range=FLARE_TIME_RANGE,
        energy_range=FLARE_ENERGY_RANGE,
        center=FLARE_CENTER,
        size=IMAGE_SIZE_ARCSEC,
        request_id=PIXEL_DATA_REQUEST_ID,
    )

    assert hdr["SRC_FILE"] == PIXEL_DATA_NAME
    assert (tmp_path / PIXEL_DATA_NAME).is_file()


def test_several_pixel_data_files_without_request_id_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """marlin() never asks, even on a terminal: the error lists the request IDs."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    with pytest.raises(ValueError, match=str(PIXEL_DATA_REQUEST_ID)):
        marlinpy.marlin(
            time_range=FLARE_TIME_RANGE,
            energy_range=FLARE_ENERGY_RANGE,
            center=FLARE_CENTER,
            size=IMAGE_SIZE_ARCSEC,
        )
