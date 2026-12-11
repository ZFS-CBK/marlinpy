"""Automatic flare location: a coarse reconstruction of the whole field of view."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .core.cpu import marlin_deconv
from .transmission import TransmissionRegistry, load_transmission
from .utils import select_transmission

# covers the same field as the full response (+-3000 arcsec) with 16 arcsec pixels
LOCATION_TRANSMISSION = "grid_1arcsec_v1_bin16"

# enough to find the brightest pixel, not to get a good image
LOCATION_ITERATIONS = 20


def locate_flare(
    counts: np.ndarray,
    pixel_rows: Sequence[str],
    grids: Sequence[str] | None,
) -> tuple[float, float]:
    """Find the brightest point of the whole field of view.

    Args:
        counts (np.ndarray): Counts of the selected detector pixels, as returned by
            select_counts.
        pixel_rows (Sequence[str]): Pixel rows the counts were selected with.
        grids (Sequence[str] | None): Grids the counts were selected with.

    Side effects:
        Downloads the coarse response (about 800 MB) if it is not stored yet.

    Returns:
        tuple[float, float]: Position (x, y) in arcsec, usable as the center of a
            viewport. Its precision is the coarse pixel size.
    """
    info = TransmissionRegistry.by_name(LOCATION_TRANSMISSION)

    full_field = load_transmission(
        info,
        range(*info.x_limits_px, info.tile_size_px),
        range(*info.y_limits_px, info.tile_size_px),
    )
    full_field = select_transmission(full_field, pixel_rows=pixel_rows, grids=grids)

    # the background is not modelled when searching for the flare
    no_background = np.zeros_like(counts)

    image = marlin_deconv(
        full_field, counts[None], no_background[None], iterations=LOCATION_ITERATIONS
    )[0]

    # the first image axis is instrument Y, the second is instrument X
    row, column = np.unravel_index(np.argmax(image), image.shape)

    x = (column + info.y_limits_px[0]) * info.scale
    y = (row + info.x_limits_px[0]) * info.scale

    return float(x), float(y)
