from __future__ import annotations

import logging
from os import getenv, getpid
from pathlib import Path
from typing import NoReturn
from urllib.parse import urljoin

import requests
from platformdirs import user_data_dir

_LOCAL_RESOURCE_DIR: Path | None = None


def _set_resource_dir(dir: str | Path) -> Path:
    """Set the resource directory where Marlin will expect
    the response and background files to be located, and to which
    missing files will be downloaded. Mind that this directory
    might fill up with a lot of space.

    Args:
        dir (str | Path):
    """
    global _LOCAL_RESOURCE_DIR
    _LOCAL_RESOURCE_DIR = Path(dir)
    if _LOCAL_RESOURCE_DIR.exists():
        if not _LOCAL_RESOURCE_DIR.is_dir():
            raise FileExistsError(f"path {dir} exists but is not a directory")
    _LOCAL_RESOURCE_DIR.mkdir(exist_ok=True, parents=True)
    return _LOCAL_RESOURCE_DIR


def _get_resource_dir() -> Path:
    """
    Returns path to directory where Marlin resources will be
    downloaded and stored. This path is guaranteed to exist.
    """

    global _LOCAL_RESOURCE_DIR
    if _LOCAL_RESOURCE_DIR is not None:
        return _LOCAL_RESOURCE_DIR

    resource_dir_env = getenv("MARLIN_RESOURCE_DIR")
    if resource_dir_env:
        return _set_resource_dir(resource_dir_env)

    return _set_resource_dir(user_data_dir(appname="marlinpy"))


def _get_resource_path(uri: str) -> Path:
    """Get a local path for a given resource (without downloading)."""
    return Path(_get_resource_dir()) / Path(*uri.split("/"))


def _get_remote_uri(uri: str):
    """Get the remote path for a resource (without downloading)."""
    REMOTE_SOURCE_DEFAULT = "http://www.cbk.pan.wroc.pl/marlin/data/"
    remote_source = getenv("MARLIN_REMOTE_URL", REMOTE_SOURCE_DEFAULT)
    assert remote_source.endswith("/"), "MARLIN_REMOTE_URL must end with a slash (/)"
    return urljoin(remote_source, uri)


def _download_resource(remote_url: str, local_path: Path):
    """Download the resource from remote_url to local_path.

    The file is written under a temporary name and renamed when complete, so
    concurrent processes never read a partially downloaded file."""
    logging.info(f"downloading {remote_url} -> {local_path}")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(remote_url, stream=True)
    response.raise_for_status()
    part_path = local_path.with_name(f"{local_path.name}.{getpid()}.part")
    with open(part_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    part_path.replace(local_path)


def fetch_resource(uri: str) -> Path:
    """Fetch the resource, given by the resource uri. Resource
    uri is a"""

    resource_path = _get_resource_path(uri)

    if resource_path.exists():
        logging.debug(f"found {resource_path}")
        return resource_path

    _download_resource(_get_remote_uri(uri), resource_path)
    return resource_path
