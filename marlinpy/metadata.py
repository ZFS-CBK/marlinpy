"""FITS header cards describing the observation and the reconstruction of a MARLIN image."""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from typing import Sequence

import astropy.units as u
from astropy.io import fits
from astropy.time import Time

# copied unchanged from the primary header of the pixel data file
_SOURCE_KEYS = ("OBSRVTRY", "TELESCOP", "INSTRUME", "TIMESYS", "EAR_TDEL", "SUN_TIME")


def observation_header(
    filename: str,
    interval: tuple[Time, Time],
    energy_range: tuple[float, float],
) -> fits.Header:
    """Time, instrument and energy information of a reconstructed image.

    Times are UTC at the spacecraft, as in the pixel data. DATE_EAR and DATE_SUN
    give the start time corrected for light travel time to Earth and from the Sun,
    using the light time differences stored in the pixel data file.

    Args:
        filename (str): Pixel data FITS file.
        interval (tuple[Time, Time]): Start and end of the integrated time bins.
        energy_range (tuple[float, float]): Energy range in keV.

    Returns:
        fits.Header: Header cards.
    """

    source = fits.getheader(filename, 0)
    start, end = interval
    hdr = fits.Header()

    for key in _SOURCE_KEYS:
        if key in source:
            hdr[key] = (source[key], source.comments[key])

    hdr["DATE-OBS"] = (start.isot, "Start of integration (UTC at S/C)")
    hdr["DATE-BEG"] = (start.isot, "Start of integration (UTC at S/C)")
    hdr["DATE-AVG"] = ((start + (end - start) / 2).isot, "Middle of integration")
    hdr["DATE-END"] = (end.isot, "End of integration (UTC at S/C)")
    hdr["XPOSURE"] = (
        round((end - start).to_value(u.s), 3),
        "[s] Duration of integration",
    )

    if "EAR_TDEL" in source:
        date_earth = start + source["EAR_TDEL"] * u.s
        hdr["DATE_EAR"] = (date_earth.isot, "Start of integration, corrected to Earth")
    if "SUN_TIME" in source:
        date_sun = start - source["SUN_TIME"] * u.s
        hdr["DATE_SUN"] = (date_sun.isot, "Start of integration, corrected to Sun")

    hdr["ENERGY_L"] = (energy_range[0], "[keV] Lower limit of energy range")
    hdr["ENERGY_H"] = (energy_range[1], "[keV] Upper limit of energy range")
    hdr["SRC_FILE"] = (os.path.basename(filename), "Pixel data file")

    return hdr


def reconstruction_header(
    transmission_name: str,
    background_source: str,
    pixel_rows: Sequence[str],
    grids: Sequence[str],
    iterations: int,
    pointing_correction: str | None,
) -> fits.Header:
    """Parameters of the MARLIN reconstruction.

    Args:
        transmission_name (str): Transmission (response) version.
        background_source (str): Background tables version or file.
        pixel_rows (Sequence[str]): Pixel rows used (TOP, BOT, MID).
        grids (Sequence[str]): Grids used.
        iterations (int): Number of deconvolution iterations.
        pointing_correction (str | None): Version of the pointing correction applied
            to the image position, None if none was applied.

    Returns:
        fits.Header: Header cards.
    """

    try:
        marlinpy_version = version("marlinpy")
    except PackageNotFoundError:
        marlinpy_version = "unknown"

    hdr = fits.Header()
    hdr["IMG_ALG"] = ("MARLIN", "Image reconstruction algorithm")
    hdr["MARLINV"] = (marlinpy_version, "marlinpy version")
    hdr["TRANSMIS"] = (transmission_name, "MARLIN transmission (response) version")
    hdr["BKG_SRC"] = (os.path.basename(background_source), "Background tables")
    hdr["PIXELS"] = ("+".join(pixel_rows), "Detector pixel rows used")
    hdr["GRIDS"] = (" ".join(grids), "Grids used")
    hdr["POINTCOR"] = (str(pointing_correction), "Pointing correction version")
    hdr["ITERS"] = (iterations, "Number of deconvolution iterations")
    return hdr
