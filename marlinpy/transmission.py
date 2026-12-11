from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .resource import fetch_resource

NUM_ALL_PIXELS = 360


@dataclass(frozen=True)
class TransmissionInfo:
    """
    This class holds the information for one version of Marlin transmission.
    Each version will have an unique name. Size of a tile, scale (arcsec/pix)
    as well as extent of the transmission may vary. Note that this information
    may change in the future so do not rely on it for any stable codes.
    """

    name: str
    """identifier of the transmission"""
    tile_size_px: int
    """Size of one response tile (square tiles are assumed)."""
    scale: float
    """Image scale, in arcsec/pix"""
    x_limits_px: tuple[float, float]
    """Tuple determining the reconstruction limits in X, pixel data axis (not physical!)"""
    y_limits_px: tuple[float, float]
    """Tuple determining the reconstruction limits in Y, pixel data axis (not physical!)"""


class TransmissionRegistry:
    """
    This class keeps the registry of all computed transmissions. When a
    new transmission is released by ZFS, an entry will be added here,
    and old transmissions will be as much as possible kept in place
    in order to facilitate reproducibility of results.
    """

    _TRANSMISSION_META = {
        "grid_test_1arcsec": TransmissionInfo(
            name="grid_test_1arcsec",
            tile_size_px=50,
            scale=1.0,
            x_limits_px=(-500, 500),
            y_limits_px=(-500, 500),
        ),
        "grid_1arcsec_v1": TransmissionInfo(
            name="grid_1arcsec_v1",
            tile_size_px=100,
            scale=1.0,
            x_limits_px=(-3000, 3000),
            y_limits_px=(-3000, 3000),
        ),
        # grid_1arcsec_v1 block-averaged with bin_transmission (misc/bin_transmission.py)
        "grid_1arcsec_v1_bin2": TransmissionInfo(
            name="grid_1arcsec_v1_bin2",
            tile_size_px=50,
            scale=2.0,
            x_limits_px=(-1500, 1500),
            y_limits_px=(-1500, 1500),
        ),
        "grid_1arcsec_v1_bin4": TransmissionInfo(
            name="grid_1arcsec_v1_bin4",
            tile_size_px=50,
            scale=4.0,
            x_limits_px=(-750, 750),
            y_limits_px=(-750, 750),
        ),
        "grid_1arcsec_v1_bin8": TransmissionInfo(
            name="grid_1arcsec_v1_bin8",
            tile_size_px=25,
            scale=8.0,
            x_limits_px=(-375, 375),
            y_limits_px=(-375, 375),
        ),
        # 17 px tiles: the only size aligning tiles with the extent (-187..186 px)
        "grid_1arcsec_v1_bin16": TransmissionInfo(
            name="grid_1arcsec_v1_bin16",
            tile_size_px=17,
            scale=16.0,
            x_limits_px=(-187, 187),
            y_limits_px=(-187, 187),
        ),
    }

    _DEFAULT_TRANSMISSION = "grid_1arcsec_v1"

    @classmethod
    def by_name(cls, name: str | None = None) -> TransmissionInfo:
        """Find transmission data by the version name.

        Args:
            name (str): Version name.

        Raises:
            ValueError: If the transmission with the given name does not exist.

        Returns:
            TransmissionInfo: Entry of metadata for a requested transmission.
        """
        name = name or cls._DEFAULT_TRANSMISSION
        if name not in cls._TRANSMISSION_META:
            trans_avail = ", ".join(cls._TRANSMISSION_META.keys())
            raise ValueError(
                f"transmission {name} does not exist, choose one of the following: {trans_avail}"
            )
        return cls._TRANSMISSION_META[name]


@dataclass
class ViewportArcsec:
    """This class contains the position of the center
    and size of a square crop of image reconstruction.
    All of the dimensions are in arcsec."""

    x_center: float
    y_center: float
    img_size: float


@dataclass
class ViewportPx:
    """This class contains the position of the center
    and size of a square crop of image reconstruction.
    All of the dimensions are in pixels."""

    x_center: int
    y_center: int
    img_size: int

    @staticmethod
    def from_arcsec(
        view_arcsec: "ViewportArcsec",
        info: TransmissionInfo,
    ) -> ViewportPx:
        """
        Compute the coordinates of box in pixels based on arcseconds position


        Args:
            x_center_arcsec (float): x_center_arcsec
            y_center_arcsec (float): y_center_arcsec
            img_size_arcsec (float): img_size_arcsec
            info (TransmissionInfo): transmission information

        Returns:
            ViewportPx: view box information expressed in pixels
        """

        x_center_px = round(view_arcsec.y_center / info.scale)
        y_center_px = round(view_arcsec.x_center / info.scale)
        img_size_px = round(view_arcsec.img_size / info.scale)

        if img_size_px % 2 == 0:
            img_size_px += 1

        return ViewportPx(
            x_center=x_center_px, y_center=y_center_px, img_size=img_size_px
        )

    @staticmethod
    def convert(
        viewport: ViewportArcsec | ViewportPx, info: TransmissionInfo
    ) -> ViewportPx:
        """Converts any type of viewport (arcsec or pixel) into pixel viewport."""
        if isinstance(viewport, ViewportPx):
            return viewport
        elif isinstance(viewport, ViewportArcsec):
            return ViewportPx.from_arcsec(viewport, info)
        else:
            raise TypeError("viewport must be types ViewportArcsec or ViewportPx")


def get_tile_list(
    info: TransmissionInfo,
    box: ViewportPx | ViewportArcsec,
) -> tuple[tuple[int], tuple[int]]:
    """Based on the transmission information and given box, generate
    a list of transmission tiles covering the region.

    Args:
        info (TransmissionInfo): Transmission info retrieved
            from TransmissionRegistry.
        box (ViewportPx | ViewportArcsec): requested box, in arcseconds
            or in pixels.

    Returns:
        tuple[tuple[int], tuple[int]]: Lists of lower-left corners of tiles
            in x and y directions.
    """

    box = ViewportPx.convert(box, info)

    half_size_px = box.img_size // 2

    x_start_tile = (
        (box.x_center - half_size_px) // info.tile_size_px
    ) * info.tile_size_px
    y_start_tile = (
        (box.y_center - half_size_px) // info.tile_size_px
    ) * info.tile_size_px

    x_end_tile = box.x_center + half_size_px + 1
    y_end_tile = box.y_center + half_size_px + 1

    x_tiles = tuple(range(x_start_tile, x_end_tile, info.tile_size_px))
    y_tiles = tuple(range(y_start_tile, y_end_tile, info.tile_size_px))

    return x_tiles, y_tiles


@dataclass
class MarlinTransmission:
    """
    This class holds Marlin transmission. It contains the information about
    the limits of the transmission, as well as transmission metadata.
    To be added is some information which contains which pixels are present
    in the transmission.
    """

    trans: np.ndarray
    """Transmission weights"""
    weights: np.ndarray
    """Normalization weights"""
    x_limits_px: tuple[int, int]
    """Limits of this transmission section in X"""
    y_limits_px: tuple[int, int]
    """Limits of this transmission section in Y"""
    info: TransmissionInfo
    """Info about the transmission version from which this slice was generated."""


def _load_tile(
    trans_name: str,
    x: int,
    y: int,
) -> np.ndarray:
    """Loads one tile of the transmission, given the version string,
    x and y coordinates.

    Args:
        trans_name (str): Transmission version string.
        x (int): X coord (pixel)
        y (int): Y coord (pixel)
        source (str, optional): Path to the repository where the transmission
            data is stored.

    Raises:
        NotImplementedError: raised when the transmission is to be downloaded

    Returns:
        np.ndarray: numpy array with transmission section
    """

    filename = fetch_resource(f"transmission/{trans_name}/{x}_{y}.npz")
    data = np.load(filename)
    return data


def load_transmission(
    info: TransmissionInfo,
    x_tiles: Sequence[int],
    y_tiles: Sequence[int],
) -> MarlinTransmission:
    """Loads the transmission into MarlinTransmission dataclass,
    based on the tile lists generated by get_tile_list().

    Args:
        info (TransmissionInfo): Transmission metadata retrieved from TransmissionRegistry.
        x_tiles (Sequence[int]): lists of tiles retrieved from get_tile_list()
        y_tiles (Sequence[int]): lists of tiles retrieved from get_tile_list()
        source (str, optional): Path to the repository where the transmission
            data is stored. If "auto" is given (default), it will try to get this path from
            MARLIN_TRANSMISSION_DIR environment variable, otherwise use the default
            location which is persistent across system restarts.

    Returns:
        MarlinTransmission: Transmission loaded for requested tiles.
    """

    trans_tiles = []
    waga_tiles = []

    for i, x in enumerate(x_tiles):
        trans_row = []
        waga_row = []
        for j, y in enumerate(y_tiles):
            data = _load_tile(info.name, x, y)
            trans_row.append(data["trans"])
            waga_row.append(data["waga"])

        # Sklejamy w poziomie
        trans_tiles.append(np.concatenate(trans_row, axis=2))
        waga_tiles.append(np.concatenate(waga_row, axis=2))

    return MarlinTransmission(
        trans=np.concatenate(trans_tiles, axis=1),
        weights=np.concatenate(waga_tiles, axis=1),
        x_limits_px=(x_tiles[0], x_tiles[-1] + info.tile_size_px),
        y_limits_px=(y_tiles[0], y_tiles[-1] + info.tile_size_px),
        info=info,
    )


def crop_transmission(
    trans: MarlinTransmission,
    box: ViewportPx,
) -> MarlinTransmission:
    """Crops transmission to exact pixel dimensions. Example:

    ```python
    trans_cropped = crop_transmission(trans, ViewportPx(
        x_center=-100, y_center=100, img_size=50))
    ```

    Args:
        trans (MarlinTransmission): Transmission to crop.
        box (ViewportPx): Box to crop, in global coordinates of transmission.

    Returns:
        MarlinTransmission: cropped transmission
    """

    if not isinstance(box, ViewportPx):
        raise TypeError("box must be given as ViewportPx class!")

    half_size_px = box.img_size // 2

    x_cut = (box.x_center - half_size_px) - trans.x_limits_px[0]
    y_cut = (box.y_center - half_size_px) - trans.y_limits_px[0]
    print(f"x_cut = {x_cut}, y_cut = {y_cut}")

    trans_crp = trans.trans[
        :, x_cut : x_cut + box.img_size, y_cut : y_cut + box.img_size
    ]
    waga_crp = trans.weights[
        :, x_cut : x_cut + box.img_size, y_cut : y_cut + box.img_size
    ]

    return MarlinTransmission(
        trans=trans_crp,
        weights=waga_crp,
        x_limits_px=(box.x_center - half_size_px, box.x_center + half_size_px),
        y_limits_px=(box.y_center - half_size_px, box.y_center + half_size_px),
        info=trans.info,
    )


def bin_transmission(
    trans: MarlinTransmission,
    factor: int,
    info: TransmissionInfo,
) -> MarlinTransmission:
    """Block-average a fine transmission into coarse pixels of factor x factor.

    Coarse pixel j covers fine pixels [j * factor - factor // 2, j * factor - factor // 2 + factor),
    so its centre stays at j * factor fine pixels (to within half a fine pixel). Averaging, not
    summing, keeps the model sum(trans * image) consistent: a coarse image pixel then holds the
    total flux of its area. NaN fine pixels (outside the source extent) are skipped.

    Args:
        trans (MarlinTransmission): Fine transmission. Both spatial sizes must be divisible by
            factor, and x/y_limits_px[0] + factor // 2 must be too.
        factor (int): Binning factor.
        info (TransmissionInfo): Metadata of the resulting coarse transmission.

    Returns:
        MarlinTransmission: Coarse transmission, limits in coarse pixels (end-exclusive).
    """

    def block_mean(array: np.ndarray) -> np.ndarray:
        n_rows, size_x, size_y = array.shape
        blocks = array.reshape(
            n_rows, size_x // factor, factor, size_y // factor, factor
        )
        return np.nanmean(blocks, axis=(2, 4))

    shift = factor // 2
    for limit in (trans.x_limits_px[0], trans.y_limits_px[0]):
        if (limit + shift) % factor != 0:
            raise ValueError(f"limit {limit} not aligned for binning by {factor}")

    coarse_trans = block_mean(trans.trans)
    x_start = (trans.x_limits_px[0] + shift) // factor
    y_start = (trans.y_limits_px[0] + shift) // factor

    return MarlinTransmission(
        trans=coarse_trans,
        weights=block_mean(trans.weights),
        x_limits_px=(x_start, x_start + coarse_trans.shape[1]),
        y_limits_px=(y_start, y_start + coarse_trans.shape[2]),
        info=info,
    )


def fetch_transmission(
    name: str | None = None,
    box: ViewportArcsec | ViewportPx | None = None,
) -> list[Path]:
    """Download the tiles of a transmission that are not stored locally yet.

    Use it to pre-fetch the response before reconstructing (it can be large).

    Args:
        name (str, optional): Transmission version; the default one if not given.
        box (ViewportArcsec | ViewportPx, optional): Region to cover; all tiles
            of the transmission if not given.

    Returns:
        list[Path]: Local paths of the tiles.
    """
    info = TransmissionRegistry.by_name(name)
    if box is None:
        x_tiles = range(*info.x_limits_px, info.tile_size_px)
        y_tiles = range(*info.y_limits_px, info.tile_size_px)
    else:
        x_tiles, y_tiles = get_tile_list(info, box)

    return [
        fetch_resource(f"transmission/{info.name}/{x}_{y}.npz")
        for x in x_tiles
        for y in y_tiles
    ]


def load_transmission_simple(
    box: ViewportArcsec | ViewportPx,
    name: str = "grid_test_1arcsec",
) -> MarlinTransmission:
    """_summary_

    Args:
        box (ViewportArcsec | ViewportPx): Region of transmission to be loaded
        name (str, optional): Name of the transmission version.
        source (str, optional): Path to the repository where the transmission
            data is stored. If "auto" is given (default), it will try to get this path from
            MARLIN_TRANSMISSION_DIR environment variable, otherwise use the default
            location which is persistent across system restarts.

    Returns:
        MarlinTransmission: Transmission cropped, ready for pixel selection
    """
    info = TransmissionRegistry.by_name(name)
    box = ViewportPx.convert(box, info)
    print(box)
    x_tiles, y_tiles = get_tile_list(info, box)
    print(f"x_tiles = {x_tiles}, y_tiles = {y_tiles}")
    transm = load_transmission(info, x_tiles, y_tiles)
    return crop_transmission(transm, box)
