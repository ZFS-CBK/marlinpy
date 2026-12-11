from __future__ import annotations

import argparse
import os
import sys
from time import perf_counter
from collections.abc import Sequence
from typing import Any, Literal
from astropy.io import fits
from astropy.time import Time
from stixpy.coordinates.transforms import get_hpc_info

import numpy as np
import astropy.units as u

from marlinpy import (
    get_background,
    integrate_counts,
    load_transmission_simple,
    marlin_deconv,
    select_counts,
    read_pixel_data,
    select_transmission,
    ViewportArcsec,
)

from marlinpy.archive import download_pixel_data, search_pixel_data
from marlinpy.background import _DEFAULT_BACKGROUND, fetch_background
from marlinpy.location import locate_flare
from marlinpy.metadata import observation_header, reconstruction_header
from marlinpy.preview import save_preview
from marlinpy.transmission import (
    TransmissionInfo,
    TransmissionRegistry,
    ViewportPx,
    fetch_transmission,
)
from marlinpy.utils import DEFAULT_GRIDS, DEFAULT_PIXEL_ROWS, integration_interval
from marlinpy.wcs import (
    DEFAULT_POINTING_CORRECTION,
    get_pointing_transform,
    make_wcs_header,
)


def _ranges_as_list(value: Any) -> tuple[list, bool]:
    """
    Wrap a single range into a list of ranges.

    Args:
        value: A range (pair of strings or numbers), or a list of ranges.

    Returns:
        tuple[list, bool]: The ranges as a list, and whether the input was a list.
    """
    if np.isscalar(value[0]):
        return [value], False

    return list(value), True


def _broadcast(items: list, n_images: int, what: str) -> list:
    """
    Repeat a one-item list to n_images items.

    Args:
        items (list): One item, or n_images items.
        n_images (int): Number of images in the batch.
        what (str): Name of the argument, for the error message.

    Raises:
        ValueError: If the list has neither one nor n_images items.

    Returns:
        list: List of n_images items.
    """
    if len(items) == 1:
        return items * n_images
    if len(items) != n_images:
        raise ValueError(
            f"{what} has {len(items)} items, expected 1 or {n_images} (as the others)"
        )

    return items


def marlin(
    *,
    time_range: tuple[str, str] | list[tuple[str, str]],
    energy_range: tuple[float, float] | list[tuple[float, float]],
    center: tuple[float, float] | Literal["auto"],
    size: float,
    filename: str | None = None,
    request_id: int | None = None,
    pixel_rows: tuple[str, ...] = DEFAULT_PIXEL_ROWS,
    grids: Sequence[str] | None = None,
    background: str | None = None,
    transmission: str | None = None,
    iterations: int = 200,
    pointing_correction: str | None = DEFAULT_POINTING_CORRECTION,
    output: str | list[str] | None = None,
    preview: bool = True,
) -> tuple[np.ndarray, Any] | list[tuple[np.ndarray, Any]]:
    """
    Run MARLIN reconstruction algorithm.

    All arguments are passed by name.

    Time ranges, energy ranges and output names can be given as lists to reconstruct
    a batch of images (for example a time series or several energy bands) of one
    file and field of view. The response and the pixel data are then loaded once and
    all images are reconstructed in one call of the kernel. A list of one item
    is repeated for all images; other lists must have equal lengths.

    Args:
        time_range (tuple[str, str] | list): Time range given as strings, or a list
            of them.
        energy_range (tuple[float, float] | list): Energy range, given in keV, or a
            list of them.
        center (tuple[float, float] | "auto"): Position (x, y) of the image center
            in arcsec. "auto" finds the flare, using the counts averaged over all
            images of a batch; its first use downloads about 800 MB of response.
        size (float): Width and height of the image in arcsec.
        filename (str, optional): FITS file with pixel data. By default the file
            covering all time ranges is downloaded from the STIX archive to the
            current directory.
        request_id (int, optional): STIX request ID of the file to download, needed
            when several files cover the time ranges. Not allowed with filename.
        pixel_rows (tuple[str], optional): Pixel rows to use: any of "TOP", "BOT",
           "MID" (small pixels, only alone). Several rows are averaged.
           Defaults to ("TOP", "BOT").
        grids (Sequence[str], optional): List of grids to use for reconstruction.
           The default excludes grids finer than number 3.
        background (str, optional): Path to the background file, or name of
           the file to be downloaded from the server.
        transmission (str, optional): Name of the transmission version.
        iterations (int, optional): Number of deconvolution iterations. Defaults to 200.
        pointing_correction (str | None, optional): Version of the correction of the
            flare position in the WCS header; None for no correction. Defaults to "v1".
        output (str | list[str], optional): Name of the output files, or a list
           of them. By default it is generated from the input file name (with
           the image number added when there are several images).
        preview (bool, optional): Also write a PNG plot of every image, named
            <output name>_preview.png. Defaults to True.

    Raises:
        ValueError: If center is a string other than "auto", the lists given have
            different lengths, the pointing correction version is unknown, or both
            filename and request_id are given.
        PixelDataChoiceError: If no single file to download can be chosen.

    Returns:
        tuple[np.ndarray, Header]: Reconstructed image and its FITS header. If any of
            time_range, energy_range, output was a list: a list of such tuples,
            one per image.
    """
    get_pointing_transform(pointing_correction)  # fail early on a wrong version

    if isinstance(center, str) and center != "auto":
        raise ValueError(f'center must be (x, y) or "auto", not {center!r}')

    time_ranges, time_is_list = _ranges_as_list(time_range)
    energy_ranges, energy_is_list = _ranges_as_list(energy_range)

    if filename is not None and request_id is not None:
        raise ValueError("Give either filename or request_id, not both.")

    if filename is None:
        filename = _fetch_pixel_data(_time_span(time_ranges), request_id, ask=False)

    if output is None:
        default_name = os.path.splitext(os.path.basename(filename))[0]
        n_names = max(len(time_ranges), len(energy_ranges))
        output_names = (
            [default_name]
            if n_names == 1
            else [f"{default_name}_{i}" for i in range(n_names)]
        )
        output_is_list = False
    elif isinstance(output, str):
        output_names, output_is_list = [output], False
    else:
        output_names, output_is_list = list(output), True

    n_images = max(len(time_ranges), len(energy_ranges), len(output_names))
    time_ranges = _broadcast(time_ranges, n_images, "time_range")
    energy_ranges = _broadcast(energy_ranges, n_images, "energy_range")
    output_names = _broadcast(output_names, n_images, "output")

    # TODO: print the summary of what is being reconstructed and with what parameters

    pixel_data = read_pixel_data(filename)

    counts_list = []
    background_list = []

    for time_range_i, energy_range_i in zip(time_ranges, energy_ranges):
        stix_counts = integrate_counts(pixel_data, time_range_i, energy_range_i)
        stix_counts = select_counts(stix_counts, pixel_rows=pixel_rows, grids=grids)
        if not np.isfinite(stix_counts.value).all():
            raise ValueError(
                f"{filename} has no data for pixel rows {', '.join(pixel_rows)}"
            )
        counts_list.append(stix_counts.value)

        rates = get_background(time_range_i, energy_range_i, source=background)
        rates = select_counts(rates, pixel_rows=pixel_rows, grids=grids)
        background_list.append(rates.value)

    if isinstance(center, str):
        center = locate_flare(np.mean(counts_list, axis=0), pixel_rows, grids)
        print(f"Flare located at x = {center[0]:.0f}, y = {center[1]:.0f} arcsec.")

    view = ViewportArcsec(*center, size)
    trans = load_transmission_simple(view, name=transmission)
    trans = select_transmission(trans, pixel_rows=pixel_rows, grids=grids)

    tic = perf_counter()

    images: np.ndarray = marlin_deconv(
        trans,
        np.stack(counts_list),
        np.stack(background_list),
        iterations=iterations,
    )

    print(f"Reconstruction time: {perf_counter() - tic:.3f} s.")

    results = []

    for image, time_range_i, energy_range_i, output_name_i in zip(
        images, time_ranges, energy_ranges, output_names
    ):
        interval = integration_interval(pixel_data, time_range_i)

        hdr = make_wcs_header(
            image,
            (interval[0].isot, interval[1].isot),
            view.x_center,
            view.y_center,
            trans.info.scale,
            pointing_correction,
        )

        hdr.update(observation_header(filename, interval, energy_range_i))
        hdr.update(
            reconstruction_header(
                transmission_name=trans.info.name,
                background_source=background or _DEFAULT_BACKGROUND,
                pixel_rows=pixel_rows,
                grids=grids or DEFAULT_GRIDS,
                iterations=iterations,
                pointing_correction=pointing_correction,
            )
        )

        hdu = fits.PrimaryHDU(data=image, header=hdr)
        hdu.writeto(f"{output_name_i}_out.fits", overwrite=True)

        if preview:
            save_preview(f"{output_name_i}_preview.png", image, hdr)

        results.append((image, hdr))

    if time_is_list or energy_is_list or output_is_list:
        return results

    return results[0]


def marlin_fetch(
    time_range: tuple[str, str],
    center: tuple[float, float],
    size: float,
    transmission: str | None = None,
    background: str | None = None,
) -> None:
    """Download everything marlin() needs for these arguments, without reconstructing.

    That is the transmission tiles covering the image, the background tables and the
    STIX ephemeris data. Files already stored locally are not downloaded again.

    Args:
        time_range (tuple[str, str]): Time range given as strings.
        center (tuple[float, float]): Image center, as passed to marlin().
        size (float): Image size in arcsec.
        transmission (str, optional): Name of the transmission version.
        background (str, optional): Background tables, as passed to marlin().
    """
    fetch_transmission(transmission, ViewportArcsec(*center, size))
    fetch_background(background)
    get_hpc_info(Time(time_range[0]), Time(time_range[1]))


class PixelDataChoiceError(ValueError):
    """No single pixel data file of the STIX archive can be chosen for download."""


def _choose_pixel_data(files, request_id: int | None, ask: bool) -> int:
    """Pick which of the archive files to use.

    Args:
        files (StixQueryResponse): Files returned by search_pixel_data.
        request_id (int, optional): STIX request ID of the wanted file.
        ask (bool): With several files and no request_id, ask on the terminal
            which one to use.

    Raises:
        PixelDataChoiceError: If there is no file, no file with request_id, or
            several files, no request_id and no way to ask.

    Side effects:
        When asking: prints the list and reads the answer.

    Returns:
        int: Index of the chosen file in `files`.
    """
    if len(files) == 0:
        raise PixelDataChoiceError(
            "No pixel data file in the STIX archive covers the time range."
        )

    # written the way the choice is made, so that it can be copied
    option = "--request-id " if ask else "request_id="
    listing = "\n".join(
        f"  {option}{row['Request ID']}   {row['Start Time'].iso[:19]} to"
        f" {row['End Time'].iso[:19]}"
        f" ({(row['End Time'] - row['Start Time']).to_value(u.min):.0f} min)"
        for row in files
    )

    if request_id is not None:
        for index, row in enumerate(files):
            if row["Request ID"] == request_id:
                return index

        raise PixelDataChoiceError(
            f"Request {request_id} is not among the pixel data files covering "
            f"the time range:\n{listing}"
        )

    if len(files) == 1:
        return 0

    if not (ask and sys.stdin.isatty() and sys.stdout.isatty()):
        raise PixelDataChoiceError(
            "Several pixel data files cover your time range. "
            f"Choose one of them by adding:\n{listing}"
        )

    request_ids = [str(request) for request in files["Request ID"]]

    print(f"Several pixel data files cover your time range:\n{listing}")
    while True:
        answer = input("Which one? Type its request ID: ").strip()
        if answer in request_ids:
            return request_ids.index(answer)


def _fetch_pixel_data(
    time_range: tuple[str, str], request_id: int | None, ask: bool
) -> str:
    """Download the pixel data file covering a time range from the STIX archive.

    Args:
        time_range (tuple[str, str]): Time range given as strings.
        request_id (int, optional): STIX request ID of the wanted file.
        ask (bool): Ask on the terminal if several files match.

    Raises:
        PixelDataChoiceError: If no single file can be chosen.

    Side effects:
        Network access; writes the file to the current directory (unless already there).

    Returns:
        str: Path of the downloaded file.
    """
    files = search_pixel_data(time_range)
    chosen = _choose_pixel_data(files, request_id, ask)

    print(f"Pixel data: request {files[chosen]['Request ID']}")
    return str(download_pixel_data(files[chosen : chosen + 1]))


def _time_span(time_ranges: list[list[str]]) -> tuple[str, str]:
    """Find the shortest time range containing all the given ranges.

    Args:
        time_ranges (list[list[str]]): Time ranges, each as [start, end] strings.

    Returns:
        tuple[str, str]: Earliest start and latest end, as ISO strings.
    """
    starts = Time([time_range[0] for time_range in time_ranges])
    ends = Time([time_range[1] for time_range in time_ranges])

    return starts.min().isot, ends.max().isot


def _output_names(prefix: str | None, n_images: int) -> str | list[str] | None:
    """Build the output name(s) for the images of one command.

    Args:
        prefix (str, optional): Value of --output.
        n_images (int): Number of images requested.

    Returns:
        str | list[str] | None: The prefix itself for one image, the prefix with
            _0, _1, ... appended for several, None if there is no prefix.
    """
    if prefix is None or n_images == 1:
        return prefix

    return [f"{prefix}_{i}" for i in range(n_images)]


def marlin_entrypoint() -> None:
    """CLI entrypoint for marlin."""
    parser = argparse.ArgumentParser(description="Marlin reconstruction tool")

    pixel_data_source = parser.add_mutually_exclusive_group()
    pixel_data_source.add_argument(
        "filename",
        nargs="?",
        help="Input FITS file (default: download from the STIX archive the pixel "
        "data covering --time)",
    )
    pixel_data_source.add_argument(
        "--request-id",
        type=int,
        metavar="ID",
        help="STIX request ID of the pixel data file to download, needed when "
        "several files cover --time",
    )
    parser.add_argument(
        "--time",
        nargs=2,
        action="append",
        metavar=("START", "END"),
        required=True,
        help="Time range in ISO format. Repeat the option to reconstruct several "
        "time intervals (one image each).",
    )
    parser.add_argument(
        "--energy",
        nargs=2,
        action="append",
        type=float,
        required=True,
        help="Energy range in keV. Repeat the option to reconstruct several energy "
        "bands (one image each). A single --time or --energy is used for all images.",
    )
    center_source = parser.add_mutually_exclusive_group(required=True)
    center_source.add_argument(
        "--center",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="Center coordinates in arcsec.",
    )
    center_source.add_argument(
        "--auto-center",
        action="store_true",
        help="Find the flare and center the image on it (downloads about 800 MB of "
        "response the first time).",
    )
    parser.add_argument(
        "--size",
        type=float,
        required=True,
        help="Image size in arcsec",
    )
    parser.add_argument(
        "--pixel-rows",
        nargs="+",
        default=DEFAULT_PIXEL_ROWS,
        choices=["TOP", "BOT", "MID"],
        help="Pixel rows to use, averaged if several; MID only alone (default: TOP BOT)",
    )
    parser.add_argument(
        "--grids",
        nargs="*",
        default=None,
        help="List of grids to use (default: nr 3 and coarser)",
    )
    parser.add_argument(
        "--background",
        metavar="NAME",
        help=f"Background tables version to use (default: {_DEFAULT_BACKGROUND})",
    )
    parser.add_argument(
        "--transmission",
        metavar="NAME",
        help=(
            f"Transmission to use for reconstruction"
            f" (default: {TransmissionRegistry._DEFAULT_TRANSMISSION})"
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        metavar="FILE_PREFIX",
        help="Filename output; with several images _0, _1, ... is appended "
        "(default: determined from input file name)",
    )
    parser.add_argument(
        "--iterations",
        default=200,
        type=int,
        metavar="NUMBER",
        help="Number of iterations to use for reconstruction (default: 200).",
    )
    parser.add_argument(
        "--pointing-correction",
        default=DEFAULT_POINTING_CORRECTION,
        metavar="VERSION",
        help="Version of the pointing correction of the --center position "
        f"(default: {DEFAULT_POINTING_CORRECTION}); 'none' disables it.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not write the PNG preview of the images.",
    )
    parser.add_argument(
        "--pull-only",
        action="store_true",
        help="Only download the response, background and pointing data this "
        "reconstruction needs, then exit.",
    )

    args = parser.parse_args()

    if args.auto_center and args.pull_only:
        parser.error("--pull-only needs --center: the flare is not located yet")

    if args.pull_only:
        marlin_fetch(
            _time_span(args.time),
            args.center,
            args.size,
            args.transmission,
            args.background,
        )
        return

    n_images = max(len(args.time), len(args.energy))

    filename = args.filename

    if filename is None:
        try:
            filename = _fetch_pixel_data(
                _time_span(args.time), args.request_id, ask=True
            )
        except PixelDataChoiceError as error:
            raise SystemExit(str(error))

    marlin(
        time_range=args.time,
        energy_range=args.energy,
        center="auto" if args.auto_center else tuple(args.center),
        size=args.size,
        filename=filename,
        pixel_rows=tuple(args.pixel_rows),
        grids=args.grids,
        background=args.background,
        transmission=args.transmission,
        output=_output_names(args.output, n_images),
        iterations=args.iterations,
        pointing_correction=(
            None if args.pointing_correction == "none" else args.pointing_correction
        ),
        preview=not args.no_preview,
    )
