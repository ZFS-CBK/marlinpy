from __future__ import annotations

from dataclasses import dataclass

from astropy.io import fits
import astropy.units as u
from stixpy.coordinates.frames import STIXImaging
from stixpy.coordinates.transforms import get_hpc_info
from stixpy.product import Product
from sunpy.coordinates import HeliographicStonyhurst, Helioprojective
from sunpy.map import Map, make_fitswcs_header
from sunpy.time import TimeRange


@dataclass(frozen=True)
class PointingTransform:
    """Affine correction of the flare position, in arcsec.

    The corrected position is
    x' = xx * x + xy * y + x_offset, y' = yx * x + yy * y + y_offset.

    Attributes:
        xx (float): Matrix element: x' per unit x.
        xy (float): Matrix element: x' per unit y.
        yx (float): Matrix element: y' per unit x.
        yy (float): Matrix element: y' per unit y.
        x_offset (float): Shift of x' [arcsec].
        y_offset (float): Shift of y' [arcsec].
    """

    xx: float
    xy: float
    yx: float
    yy: float
    x_offset: float
    y_offset: float


POINTING_TRANSFORMS: dict[str, PointingTransform] = {
    # Calibration on flare footpoints.
    "v1": PointingTransform(
        xx=1.004464,
        xy=0.0,
        yx=0.0,
        yy=1.012676,
        x_offset=-74.954237,
        y_offset=2.829087,
    ),
}

DEFAULT_POINTING_CORRECTION = "v1"


def get_pointing_transform(version: str | None) -> PointingTransform | None:
    """Look up a pointing correction by its version name.

    Args:
        version (str | None): Key of POINTING_TRANSFORMS, or None for no correction.

    Raises:
        ValueError: If the version is not known.

    Returns:
        PointingTransform | None: The transform, or None if version is None.
    """
    if version is None:
        return None

    if version not in POINTING_TRANSFORMS:
        raise ValueError(
            f"Unknown pointing_correction {version!r}, "
            f"available: {sorted(POINTING_TRANSFORMS)} or None"
        )

    return POINTING_TRANSFORMS[version]


def apply_pointing_transform(
    transform: PointingTransform | None, x: float, y: float
) -> tuple[float, float]:
    """Correct a flare position.

    Args:
        transform (PointingTransform | None): Correction, None leaves the position as is.
        x (float): Position along the instrument X axis [arcsec].
        y (float): Position along the instrument Y axis [arcsec].

    Returns:
        tuple[float, float]: Corrected position (x, y) [arcsec].
    """
    if transform is None:
        return x, y

    return (
        transform.xx * x + transform.xy * y + transform.x_offset,
        transform.yx * x + transform.yy * y + transform.y_offset,
    )


def make_wcs_header(
    image,
    time_range,
    x_flare,
    y_flare,
    pixel_scale,
    pointing_correction: str | None = DEFAULT_POINTING_CORRECTION,
):
    """Build the helioprojective WCS header of a reconstructed image.

    Args:
        image (np.ndarray): Reconstructed image.
        time_range (tuple[str, str]): Start and end of the integration (ISO strings).
        x_flare (float): Image center along the instrument X axis [arcsec].
        y_flare (float): Image center along the instrument Y axis [arcsec].
        pixel_scale (float): Pixel size [arcsec].
        pointing_correction (str | None): Version of the pointing correction applied to
            the image center (key of POINTING_TRANSFORMS); None for no correction.

    Returns:
        fits.Header: WCS header.
    """

    time_range_ = TimeRange(time_range[0], time_range[1])

    roll, solo_xyz, _ = get_hpc_info(time_range_.start, time_range_.end)

    solo = HeliographicStonyhurst(
        *solo_xyz, obstime=time_range_.center, representation_type="cartesian"
    )

    x_flare, y_flare = apply_pointing_transform(
        get_pointing_transform(pointing_correction), x_flare, y_flare
    )
    x_flare_stix = y_flare
    y_flare_stix = -x_flare

    coord = STIXImaging(
        x_flare_stix * u.arcsec,
        y_flare_stix * u.arcsec,
        obstime=time_range_.start,
        obstime_end=time_range_.end,
        observer=solo,
    )

    print(coord)

    hpc_ref = coord.transform_to(
        Helioprojective(observer=solo, obstime=time_range_.center)
    )
    hdr_data = make_fitswcs_header(
        image,
        hpc_ref,
        scale=[pixel_scale, pixel_scale] * u.arcsec / u.pix,
        rotation_angle=roll,
    )
    return fits.Header(hdr_data)
