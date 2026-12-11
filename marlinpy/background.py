from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.time import Time
from astropy.units import Quantity

from .resource import fetch_resource

ENERGY_RANGES_KEV = [
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (12, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (16, 18),
    (18, 20),
    (20, 22),
    (22, 25),
    (25, 28),
    (28, 32),
    (32, 36),
    (36, 40),
    (40, 45),
    (45, 50),
    (50, 56),
    (56, 63),
    (63, 70),
    (70, 76),
    (76, 84),
    (84, 100),
    (100, 120),
    (120, 150),
]

ENERGY_WIDTHS_KEV = [band[1] - band[0] for band in ENERGY_RANGES_KEV]

_DEFAULT_BACKGROUND = "bkgV1"


def fetch_background(source: str | None = None) -> Path:
    """Path of the background tables, downloaded first if needed.

    Args:
        source (str, optional): Path to an .npz file, or name of the tables on the
            MARLIN server (default: the current version).

    Returns:
        Path: Local file.
    """
    source = source or _DEFAULT_BACKGROUND
    if source.endswith(".npz"):
        return Path(source)
    return fetch_resource("background/" + source + ".npz")


def get_background(
    time_range: tuple[str, str],
    energy_range: tuple[float, float],
    source: str | None,
) -> np.ndarray:

    energy_range = tuple(e * u.keV for e in energy_range)

    energy_array = np.array(ENERGY_RANGES_KEV)
    energy_widths = np.array(ENERGY_WIDTHS_KEV)

    energy_mask = (energy_array[:, 0] < energy_range[1].value) & (
        energy_array[:, 1] > energy_range[0].value
    )
    chosen_energy = np.where(energy_mask)[0]
    band_length = np.sum(energy_widths[energy_mask])

    time = Time(time_range[0]) + (Time(time_range[1]) - Time(time_range[0])) / 2
    epoch = Time("1979-01-01T00:00:00")
    time_ut = (time - epoch).to(u.s).value

    data = np.load(fetch_background(source))
    a, b = data["a"], data["b"]

    bkg = np.exp(a * time_ut + b) * energy_widths  # ?
    bgk_selected = bkg[:, :, chosen_energy]
    bkg_sum = np.sum(bgk_selected, axis=2) / band_length

    return bkg_sum * u.ct / (u.keV * u.s * u.cm**2)
