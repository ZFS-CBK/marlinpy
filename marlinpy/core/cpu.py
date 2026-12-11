import numpy as np
from astropy.units import Quantity
import ctypes
from numpy.ctypeslib import ndpointer
import faulthandler
from pathlib import Path
import importlib.util
import os

faulthandler.enable()
from os import getenv

from ..transmission import MarlinTransmission


class FastLib:
    def __init__(self):
        spec = importlib.util.find_spec("marlinpy.core._fastmarlin")
        self.lib_path = spec.origin

        lib = ctypes.CDLL(self.lib_path)

        # Define argument types
        lib.marlin_deconv.argtypes = [
            ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),  # dets
            ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),  # background
            ctypes.c_int64,  # n_dets
            ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),  # trans
            ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),  # weights
            ctypes.c_int64,  # n_angles
            ctypes.c_int64,  # n_iterations
            ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),  # image (output)
            ctypes.c_int64,  # n_batch
        ]

        lib.marlin_deconv.restype = ctypes.c_int

        self.lib = lib

    def __call__(
        self, counts, background, trans, weights, weight_spatial, iterations, image
    ):
        n_batch = image.shape[0]
        ndet = trans.shape[0]
        nang = trans.shape[1] * trans.shape[2]

        return self.lib.marlin_deconv(
            counts, background, ndet, trans, weights, nang, iterations, image, n_batch
        )


def _python_kernel(
    counts, background, trans, weights, weight_spatial, iterations, image
):
    for _ in range(iterations):
        F_cal = np.einsum("dyx,byx->bd", trans, image) + background
        ratio = counts / F_cal
        numeral = np.einsum("bd,dyx->byx", ratio, weights)
        image[:] = image * numeral / weight_spatial


def _load_cpu_kernel():
    """Choose the deconvolution kernel, see the FASTMARLIN environment variable.

    Returns:
        Callable: The C kernel, or the Python kernel if FASTMARLIN=0 or the C
            library cannot be loaded.
    """
    if not bool(int(os.getenv("FASTMARLIN", "1"))):
        print("Fast Marlin disabled.")
        return _python_kernel

    try:
        fastlib = FastLib()
        print(f"Loading fast library successful: {fastlib.lib_path}")
        return fastlib

    except Exception as e:
        print(
            f"Loading fast library failed with error: {e}\nFalling back to Python version"
        )
        return _python_kernel


def marlin_deconv(
    trans: MarlinTransmission,
    counts: np.ndarray,
    background: np.ndarray,
    iterations: int = 200,
) -> np.ndarray:
    """
    Reconstruct a batch of images that share one transmission.

    Args:
        trans (MarlinTransmission): Transmission (detector pixels x image pixels).
        counts (np.ndarray): Counts per detector pixel, shape (n_batch, n_detectors).
        background (np.ndarray): Background per detector pixel, same shape as counts.
        iterations (int, optional): Number of iterations. Defaults to 200.

    Returns:
        np.ndarray: Images, shape (n_batch, image height, image width).
    """

    image = np.ones((counts.shape[0], *trans.trans.shape[1:]))

    if isinstance(counts, Quantity):
        raise TypeError(
            "Counts must be given as ndarray; if using astropy "
            "Quantity, first strip the units using counts.value"
        )
    if isinstance(background, Quantity):
        raise TypeError(
            "Background must be given as ndarray; if using astropy "
            "Quantity, first strip the units using background.value"
        )

    weight_spatial = np.sum(trans.weights, axis=0)

    kernel = _load_cpu_kernel()

    kernel(
        counts,
        background,
        trans.trans,
        trans.weights,
        weight_spatial,
        iterations,
        image,
    )

    return image
