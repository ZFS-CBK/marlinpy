import marlinpy
import matplotlib.pyplot as plt
from astropy.wcs import WCS

pixel_rows = ("TOP", "BOT")
grids = [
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
    # "5b",
    # "5c",
    # "8a",
    # "8b",
    # "8c",
    # "4a",
    # "4b",
    # "4c",
    # "7a",
    # "7b",
    # "7c",
    # "3a",
    # "3b",
    # "3c",
]

# pixel data file of the STIX archive, downloaded to the current directory
request_id = 2411061335
time_range = ("2024-11-06T13:37:00", "2024-11-06T13:38:00")
center = (-120, -430)
size = 80
background = "bkgV1"
transmission = "grid_test_1arcsec"
iterations = 200
energy_range = (25, 70)
output = "example"

data, hdr = marlinpy.marlin(
    request_id=request_id,
    time_range=time_range,
    energy_range=energy_range,
    center=center,
    size=size,
    output=output,
    pixel_rows=pixel_rows,
    grids=grids,
    background=background,
    transmission=transmission,
)

fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(111, projection=WCS(hdr))

im = ax.imshow(data, origin="lower")
plt.colorbar(im, ax=ax)
plt.savefig("example.png")
