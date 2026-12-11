"""Search and download of STIX L1 pixel data files from the STIX archive."""

from pathlib import Path

from astropy.time import Time
from sunpy.net import Fido
from sunpy.net import attrs as a

import stixpy.net.client  # noqa: F401  (registers a.stix with Fido)


def _keep_latest_versions(files):
    """Keep only the latest completed version of every file of a search result.

    Done here because the stixpy release available for Python 3.9 cannot do it.

    Args:
        files (StixQueryResponse): Result of the archive search.

    Returns:
        StixQueryResponse: The latest version of each file, in the original order.
            Versions ending with "U" (incomplete data) are left out.
    """
    latest_rows = {}

    for index, row in enumerate(files):
        if row["Ver"].endswith("U"):
            continue

        file_id = (row["Request ID"], row["Start Time"].isot, row["End Time"].isot)
        best = latest_rows.get(file_id)

        if best is None or row["Ver"] > files[best]["Ver"]:
            latest_rows[file_id] = index

    return files[sorted(latest_rows.values())]


def search_pixel_data(time_range: tuple[str, str]):
    """Find L1 pixel data files in the STIX archive that cover a whole time range.

    Only the latest version of each file is listed. Files covering just a part of
    the range are left out, as marlin() reads a single file.

    Args:
        time_range (tuple[str, str]): Start and end of the range, ISO strings.

    Returns:
        StixQueryResponse: Table of the files (columns "Start Time", "End Time",
            "Ver", "Request ID", "url", ...). Empty if nothing covers the range.
    """
    start, end = Time(time_range[0]), Time(time_range[1])

    query = Fido.search(
        a.Time(start, end),
        a.Instrument.stix,
        a.Level("L1"),
        a.stix.DataProduct.sci_xray_cpd,
    )
    files = query["stix"]

    if len(files) == 0:  # an empty result has no columns
        return files

    # older stixpy releases (Python 3.9) give the times as strings
    for column in ("Start Time", "End Time"):
        files[column] = Time(files[column])

    files = _keep_latest_versions(files)
    covers_range = (files["Start Time"] <= start) & (files["End Time"] >= end)
    return files[covers_range]


def download_pixel_data(file_row, directory: Path = Path(".")) -> Path:
    """Download one pixel data file; a file already present is not downloaded again.

    Args:
        file_row (StixQueryResponse): Table with exactly one file, as returned by
            search_pixel_data (for example `files[2:3]`).
        directory (Path, optional): Directory receiving the file. Defaults to the
            current directory.

    Raises:
        IOError: If the download fails.

    Side effects:
        Writes the file into `directory`.

    Returns:
        Path: Path of the file.
    """
    downloaded = Fido.fetch(file_row, path=str(directory / "{file}"))

    if downloaded.errors or not downloaded:
        raise IOError(f"download of pixel data failed: {downloaded.errors}")

    return Path(downloaded[0])
