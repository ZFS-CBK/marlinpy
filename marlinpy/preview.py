"""PNG preview of a reconstructed image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib.figure import Figure

PREVIEW_SIZE_INCHES = (6, 6)
PREVIEW_DPI = 150
PREVIEW_COLORMAP = "viridis"


def save_preview(path: str | Path, image: np.ndarray, header: fits.Header) -> None:
    """Save a plot of a reconstructed image, with coordinate axes and a color bar.

    Args:
        path (str | Path): PNG file to write; an existing file is overwritten.
        image (np.ndarray): Reconstructed image.
        header (fits.Header): FITS header of the image, providing the coordinates,
            the start of integration and the energy range.

    Side effects:
        Writes the file.
    """
    # Figure without pyplot: opens no window and leaves the user's plots alone
    figure = Figure(figsize=PREVIEW_SIZE_INCHES)
    axes = figure.add_subplot(projection=WCS(header))

    shown = axes.imshow(image, origin="lower", cmap=PREVIEW_COLORMAP)
    figure.colorbar(shown, ax=axes, shrink=0.8)

    axes.set_xlabel("X [arcsec]")
    axes.set_ylabel("Y [arcsec]")
    axes.set_title(
        f"{header['DATE-BEG']}\n" f"{header['ENERGY_L']:g}-{header['ENERGY_H']:g} keV"
    )

    figure.savefig(path, dpi=PREVIEW_DPI, bbox_inches="tight")
