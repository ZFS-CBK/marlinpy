"""Produce coarse (binned) versions of a MARLIN transmission.

Every coarse tile of a target transmission is made by block-averaging a window of the
fine transmission (see marlinpy.bin_transmission). Fine tiles are fetched from the
MARLIN server into a work directory and deleted once the sweep has passed them, so
only a few rows of fine tiles sit on disk at a time. Tiles that existed in the work
directory before the run are never deleted. Output tiles that already exist are
skipped, so an interrupted run can be resumed.

Targets are TransmissionRegistry entries; the binning factor of each is the ratio
of its pixel scale to the source pixel scale.

Example:
    python misc/bin_transmission.py --source grid_1arcsec_v1 \\
        --targets grid_1arcsec_v1_bin2 grid_1arcsec_v1_bin4 grid_1arcsec_v1_bin8 \\
        --output-dir /path/to/response_data/transmission --work-dir /path/to/tmp
"""

import argparse
from pathlib import Path

import numpy as np

from marlinpy import bin_transmission, marlin_resource_dir
from marlinpy.resource import _get_resource_path, fetch_resource
from marlinpy.transmission import (
    MarlinTransmission,
    TransmissionInfo,
    TransmissionRegistry,
)

N_ROWS = 360

# (x, y) of a fetched fine tile -> (local path, whether this run downloaded it)
FetchedTiles = dict[tuple[int, int], tuple[Path, bool]]


def coarse_tile_corners(info: TransmissionInfo) -> list[tuple[int, int]]:
    """List lower-left corners (coarse pixels) of all tiles of a transmission.

    Args:
        info: Coarse transmission metadata; limits must be multiples of tile size.

    Returns:
        (x, y) corners covering x_limits_px x y_limits_px.
    """
    x_corners = range(*info.x_limits_px, info.tile_size_px)
    y_corners = range(*info.y_limits_px, info.tile_size_px)
    return [(x, y) for x in x_corners for y in y_corners]


def fetch_fine_tile(
    info: TransmissionInfo, x: int, y: int, fetched: FetchedTiles
) -> Path:
    """Return the local path of a fine tile, downloading it if needed.

    Args:
        info: Fine transmission metadata.
        x, y: Tile corner in fine pixels.
        fetched: Registry of fetched tiles; updated in place.

    Returns:
        Local path of the tile file.
    """
    if (x, y) not in fetched:
        uri = f"transmission/{info.name}/{x}_{y}.npz"
        existed = _get_resource_path(uri).exists()
        fetched[(x, y)] = (fetch_resource(uri), not existed)

    return fetched[(x, y)][0]


def fine_window(
    info: TransmissionInfo,
    x_start: int,
    y_start: int,
    size: int,
    fetched: FetchedTiles,
) -> MarlinTransmission:
    """Assemble a square window of the fine transmission from its tiles.

    Pixels outside the fine transmission limits are NaN.

    Args:
        info: Fine transmission metadata.
        x_start, y_start: Lower corner of the window, fine pixels.
        size: Window size, fine pixels.
        fetched: Registry of fetched tiles; updated in place.

    Returns:
        Fine transmission covering [x_start, x_start + size) x [y_start, y_start + size).
    """
    trans = np.full((N_ROWS, size, size), np.nan)
    weights = np.full((N_ROWS, size, size), np.nan)

    tile = info.tile_size_px
    x_lo = max(x_start, info.x_limits_px[0])
    x_hi = min(x_start + size, info.x_limits_px[1])
    y_lo = max(y_start, info.y_limits_px[0])
    y_hi = min(y_start + size, info.y_limits_px[1])

    for tile_x in range(x_lo // tile * tile, x_hi, tile):
        for tile_y in range(y_lo // tile * tile, y_hi, tile):
            data = np.load(fetch_fine_tile(info, tile_x, tile_y, fetched))

            # overlap of this tile with the window, in fine pixels
            ox0, ox1 = max(tile_x, x_lo), min(tile_x + tile, x_hi)
            oy0, oy1 = max(tile_y, y_lo), min(tile_y + tile, y_hi)

            src = np.s_[:, ox0 - tile_x : ox1 - tile_x, oy0 - tile_y : oy1 - tile_y]
            dst = np.s_[:, ox0 - x_start : ox1 - x_start, oy0 - y_start : oy1 - y_start]
            trans[dst] = data["trans"][src]
            weights[dst] = data["waga"][src]

    return MarlinTransmission(
        trans=trans,
        weights=weights,
        x_limits_px=(x_start, x_start + size),
        y_limits_px=(y_start, y_start + size),
        info=info,
    )


def evict_fine_tiles(fetched: FetchedTiles, x_below: int, tile_size: int) -> None:
    """Delete downloaded fine tiles lying entirely below x_below (fine pixels).

    Side effects: removes files this run downloaded and their registry entries.
    """
    for (x, y), (path, downloaded) in list(fetched.items()):
        if x + tile_size <= x_below:
            if downloaded:
                path.unlink(missing_ok=True)
            del fetched[(x, y)]


def bin_all(
    source: TransmissionInfo,
    targets: dict[int, TransmissionInfo],
    output_dir: Path,
) -> None:
    """Write all tiles of the binned target transmissions.

    Coarse tiles of all factors are processed in order of their fine window start
    along x, so fine tiles can be evicted as the sweep moves on.

    Args:
        source: Fine transmission metadata.
        targets: Binning factor -> coarse transmission metadata.
        output_dir: Directory receiving <target name>/<x>_<y>.npz.

    Side effects: writes tile files; downloads and deletes fine tiles in the
    MARLIN resource directory.
    """
    jobs = []
    for factor, target in targets.items():
        shift = factor // 2
        for x, y in coarse_tile_corners(target):
            jobs.append((x * factor - shift, y * factor - shift, factor, x, y))
    jobs.sort()

    fetched: FetchedTiles = {}

    for count, (fine_x, fine_y, factor, x, y) in enumerate(jobs, start=1):
        target = targets[factor]
        out_path = output_dir / target.name / f"{x}_{y}.npz"

        if not out_path.exists():
            size = target.tile_size_px * factor
            window = fine_window(source, fine_x, fine_y, size, fetched)
            coarse = bin_transmission(window, factor, target)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(".tmp.npz")
            np.savez(tmp_path, trans=coarse.trans, waga=coarse.weights)
            tmp_path.rename(out_path)

        evict_fine_tiles(fetched, fine_x, source.tile_size_px)
        print(f"[{count}/{len(jobs)}] {target.name} {x}_{y}", flush=True)

    evict_fine_tiles(fetched, source.x_limits_px[1], source.tile_size_px)


def main() -> None:
    """CLI entry point, see module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="grid_1arcsec_v1")
    parser.add_argument("--targets", nargs="+", required=True, help="registry names")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--work-dir", type=Path, required=True, help="where fine tiles are fetched"
    )
    args = parser.parse_args()

    marlin_resource_dir(args.work_dir)

    source = TransmissionRegistry.by_name(args.source)
    targets = {}
    for name in args.targets:
        target = TransmissionRegistry.by_name(name)
        factor = round(target.scale / source.scale)
        if factor * source.scale != target.scale:
            raise ValueError(f"scale of {name} is not a multiple of {args.source}")
        targets[factor] = target
    bin_all(source, targets, args.output_dir)


if __name__ == "__main__":
    main()
