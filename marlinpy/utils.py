from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import astropy.units as u
import numpy as np
from astropy.time import Time
from stixpy.calibration.livetime import get_livetime_fraction
from stixpy.calibration.visibility import get_elut_correction
from stixpy.product import Product

from .transmission import MarlinTransmission

GRIDS_ORDER = [
    "3c",
    "5c",
    "10a",
    "8c",
    "4b",
    "5a",
    "3a",
    "7b",
    "1a",
    "2a",
    "1b",
    "9b",
    "6a",
    "9a",
    "2c",
    "1c",
    "2b",
    "10b",
    "8a",
    "10c",
    "4c",
    "7a",
    "4a",
    "8b",
    "6b",
    "7c",
    "3b",
    "5b",
    "6c",
    "9c",
]

DEFAULT_GRIDS = [
    "10a",
    "10b",
    "10c",
    "6a",
    "6b",
    "6c",
    "9a",
    "9b",
    "9c",
    "5a",
    "5b",
    "5c",
    "8a",
    "8b",
    "8c",
    "4a",
    "4b",
    "4c",
    "7a",
    "7b",
    "7c",
    "3a",
    "3b",
    "3c",
]


TRIGGER_TO_DETECTOR = [
    0,
    0,
    7,
    7,
    2,
    1,
    1,
    6,
    6,
    5,
    2,
    3,
    3,
    4,
    4,
    5,
    13,
    12,
    12,
    11,
    11,
    10,
    13,
    14,
    14,
    9,
    9,
    10,
    15,
    15,
    8,
    8,
]

PIXEL_AREAS = [
    0.096194997,
    0.096194997,
    0.096194997,
    0.096194997,
    0.096194997,
    0.096194997,
    0.096194997,
    0.096194997,
    0.010009999,
    0.010009999,
    0.010009999,
    0.010009999,
] * u.cm**2


NUM_GRIDS = 30


def _grids_indices(grids: Sequence[int]):
    selected_grids = []
    for grid_num in grids:
        selected_grids.extend(
            [
                grid_num,
                grid_num + NUM_GRIDS,
                grid_num + 2 * NUM_GRIDS,
                grid_num + 3 * NUM_GRIDS,
            ]
        )
    return selected_grids


# Pixel rows of the detectors: first pixel (A) in the counts columns, and the block of
# rows in the transmission (4 pixels x 30 detectors per row).
PIXEL_ROWS_FIRST_COLUMN = {"TOP": 0, "BOT": 4, "MID": 8}
PIXEL_ROWS_TRANSMISSION = {
    "TOP": slice(0, 120),
    "BOT": slice(120, 240),
    "MID": slice(240, 360),
}

DEFAULT_PIXEL_ROWS = ("TOP", "BOT")


def _check_pixel_rows(pixel_rows: Sequence[str]) -> None:
    """Raise ValueError unless pixel_rows is a valid, non-empty, duplicate-free selection.

    MID (small pixels) can only be used alone: averaging it with big pixels is not validated.
    """
    unknown = [row for row in pixel_rows if row not in PIXEL_ROWS_FIRST_COLUMN]
    if len(pixel_rows) == 0 or unknown:
        raise ValueError(
            f"Incorrect pixel_rows={tuple(pixel_rows)}, "
            f"use a non-empty selection of: {', '.join(PIXEL_ROWS_FIRST_COLUMN)}"
        )
    if len(pixel_rows) != len(set(pixel_rows)):
        raise ValueError("Duplicate entry found in pixel_rows.")
    if "MID" in pixel_rows and len(pixel_rows) > 1:
        raise ValueError("MID (small pixels) cannot be combined with TOP or BOT.")


def select_counts(
    counts: np.ndarray,
    pixel_rows: Sequence[str] = DEFAULT_PIXEL_ROWS,
    grids: Sequence[str] | None = None,
) -> np.ndarray:
    """Select pixel rows and grids from counts (or background) of shape (detectors, 12).

    Args:
        counts (np.ndarray): Counts per detector and pixel.
        pixel_rows (Sequence[str], optional): Any of "TOP", "BOT", "MID". Several rows
            are averaged; MID is allowed only alone. Defaults to ("TOP", "BOT").
        grids (Sequence[str], optional): Grids to keep. Defaults to DEFAULT_GRIDS.

    Returns:
        np.ndarray: Counts of the selected grids, ordered by pixel, then grid.
    """

    _check_pixel_rows(pixel_rows)

    rows = []
    for row in pixel_rows:
        first = PIXEL_ROWS_FIRST_COLUMN[row]
        rows.append(np.concatenate([counts[:, first + i] for i in range(4)]))
    counts = np.mean(np.stack(rows), axis=0)

    if grids is None:
        grids = DEFAULT_GRIDS

    if len(grids) != len(set(grids)):
        raise ValueError("Duplicate entry found in grid list.")

    selected_grid_indices = _grids_indices([GRIDS_ORDER.index(g) for g in grids])

    return counts[selected_grid_indices]


def select_transmission(
    trans: MarlinTransmission,
    pixel_rows: Sequence[str] = DEFAULT_PIXEL_ROWS,
    grids: Sequence[str] | None = None,
) -> MarlinTransmission:
    """Select pixel rows and grids from a transmission.

    Args:
        trans (MarlinTransmission): Transmission with 360 rows (TOP, BOT, MID).
        pixel_rows (Sequence[str], optional): Any of "TOP", "BOT", "MID". Several rows
            are averaged; MID is allowed only alone. Defaults to ("TOP", "BOT").
        grids (Sequence[str], optional): Grids to keep. Defaults to DEFAULT_GRIDS.

    Returns:
        MarlinTransmission: Transmission of the selected rows and grids.
    """

    _check_pixel_rows(pixel_rows)

    slices = [PIXEL_ROWS_TRANSMISSION[row] for row in pixel_rows]
    combined_trans = np.mean([trans.trans[rows] for rows in slices], axis=0)
    combined_weights = np.mean([trans.weights[rows] for rows in slices], axis=0)

    if grids is None:
        grids = DEFAULT_GRIDS

    if len(grids) != len(set(grids)):
        raise ValueError("Duplicate entry found in grid list.")

    selected_grid_indices = _grids_indices([GRIDS_ORDER.index(g) for g in grids])

    return replace(
        trans,
        trans=combined_trans[selected_grid_indices, :, :],
        weights=combined_weights[selected_grid_indices, :, :],
    )


def read_pixel_data(filename: str) -> Product:
    """Open a STIX L1 pixel data file and compute the live time fraction once.

    Args:
        filename (str): Path to the pixel data FITS file.

    Returns:
        Product: Pixel data, with an extra data column "livefrac" (per time bin and detector).
    """

    pixel_data = Product(filename)

    triggers = pixel_data.data["triggers"][:, TRIGGER_TO_DETECTOR].astype(float)[...]

    _, livefrac, _ = get_livetime_fraction(
        triggers / pixel_data.data["timedel"].to("s").reshape(-1, 1)
    )
    pixel_data.data["livefrac"] = livefrac

    return pixel_data


def load_counts(
    filename: str,
    time_range: tuple[str, str],
    energy_range: tuple[float, float],
) -> np.ndarray:
    """Read a pixel data file and integrate its counts, see integrate_counts."""

    return integrate_counts(read_pixel_data(filename), time_range, energy_range)


def _time_index(pixel_data: Product, time_range: tuple[str, str]) -> np.ndarray:
    """Indices of the time bins whose time stamp lies within time_range (inclusive)."""
    time_mask = (pixel_data.times >= Time(time_range[0])) & (
        pixel_data.times <= Time(time_range[1])
    )
    return np.argwhere(time_mask).ravel()


def integration_interval(
    pixel_data: Product,
    time_range: tuple[str, str],
) -> tuple[Time, Time]:
    """Start and end of the time bins that integrate_counts uses for time_range.

    Time stamps of pixel data mark the centres of the time bins, in UTC at the
    spacecraft (not corrected for light travel time).

    Args:
        pixel_data (Product): Pixel data opened with read_pixel_data.
        time_range (tuple[str, str]): Requested time range.

    Raises:
        ValueError: If no time bin falls within the range.

    Returns:
        tuple[Time, Time]: Start of the first and end of the last time bin.
    """

    time_index = _time_index(pixel_data, time_range)
    if len(time_index) == 0:
        raise ValueError(f"no pixel data in time range {time_range}")

    half_bin = pixel_data.data["timedel"][time_index] / 2
    start = pixel_data.times[time_index[0]] - half_bin[0]
    end = pixel_data.times[time_index[-1]] + half_bin[-1]
    return start, end


def integrate_counts(
    pixel_data: Product,
    time_range: tuple[str, str],
    energy_range: tuple[float, float],
) -> np.ndarray:
    """Integrate pixel counts over a time and energy range, corrected for live time and ELUT.

    Args:
        pixel_data (Product): Pixel data opened with read_pixel_data.
        time_range (tuple[str, str]): Time range given as strings. Time bins whose
            time stamp falls within the range (inclusive) are used.
        energy_range (tuple[float, float]): Energy range in keV.

    Raises:
        ValueError: If rcr, pixel or detector masks change within the time range.

    Returns:
        np.ndarray: Count rate per keV and cm^2, shape (detectors, 12 pixels). Pixels
            that are not recorded in the file are NaN.
    """

    energy_range = tuple(e * u.keV for e in energy_range)

    print(f"Chooosed time range: {Time(time_range[0])} - {Time(time_range[1])}")
    print(f"Chooosed energy range: {energy_range[0]} - {energy_range[1]}")

    energy_mask = (pixel_data.energies["e_low"] >= energy_range[0]) & (
        pixel_data.energies["e_high"] <= energy_range[1]
    )

    time_index = _time_index(pixel_data, time_range)
    energy_index = np.argwhere(energy_mask).ravel()

    # -----------------------------------------------------------------------------

    changed = []
    for column in ["rcr", "pixel_masks", "detector_masks"]:
        if np.unique(pixel_data.data[column][time_index], axis=0).shape[0] != 1:
            changed.append(column)
    if len(changed) > 0:
        raise ValueError(
            f"The following: {', '.join(changed)} changed in the selected time interval "
            f"please select a time interval where these are constant."
        )

    livefrac = np.asarray(pixel_data.data["livefrac"])

    # -----------------------------------------------------------------------------

    counts = pixel_data.data["counts"].astype(float)
    ct = counts[time_index][..., energy_index]
    # counts_summed = ct.sum(axis=(0, 3))

    # plot_stix_counts(counts_summed)
    # print(f"STIX Total Counts: {counts_summed.sum()}")

    # -----------------------------------------------------------------------------

    # pixels stored in the file (constant over the interval, checked above), e.g. 0-7 or 8-11
    recorded_pixels = np.flatnonzero(pixel_data.data["pixel_masks"][time_index[0]])

    e_cor_high, e_cor_low = get_elut_correction(energy_index, pixel_data)
    ct[..., 0] = ct[..., 0] * e_cor_low[:, recorded_pixels]
    ct[..., -1] = ct[..., -1] * e_cor_high[:, recorded_pixels]
    ct_summed = ct.sum(axis=(0, 3))

    lt = (livefrac * pixel_data.data["timedel"].reshape(-1, 1).to("s"))[time_index].sum(
        axis=0
    )
    abcd_rate = ct_summed / lt.reshape(-1, 1)

    e_bin = (
        pixel_data.energies[energy_index][-1]["e_high"]
        - pixel_data.energies[energy_index][0]["e_low"]
    )
    abcd_rate_kev = abcd_rate / e_bin

    recorded_counts = abcd_rate_kev / PIXEL_AREAS[recorded_pixels]

    counts = np.full((recorded_counts.shape[0], len(PIXEL_AREAS)), np.nan)
    counts = counts * recorded_counts.unit
    counts[:, recorded_pixels] = recorded_counts

    # Choosen pixels --------------------------------------------------------------

    counts = np.delete(counts, [8, 9], axis=0)  # why? - DG

    return counts
