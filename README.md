# MarlinPy -- Python implementation of MARLIN algorithm



## What is MARLIN and who may want to use it

MARLIN is an algorithm for reconstructing X-ray images of the Sun, first proposed by [Sylwester et al. (2000)](https://ui.adsabs.harvard.edu/abs/2000SoPh..197..337S/abstract), and adapted for data from the STIX instrument by [Siarkowski et al. (2020)](https://ui.adsabs.harvard.edu/abs/2020OAst...29..220S/abstract). The reconstruction method is based on the Lucy–Richardson algorithm, using detector counts together with precomputed instrument response matrices.
The original version of the program was implemented in IDL, but in 2025 the algorithm was rewritten in Python as the MARLINPy library.

Marlin is available in standard Python packaging format. It is very easy to install and use from any standard Python environment. [**Try it yourself!**](#quickstart)


### Usage and citation

If you use this code, we would appreciate an acknowledgement as follows: 

> The MARLIN code is developed and maintained at the Space Research Centre Polish Academy of Sciences. 

We also kindly suggest referencing the following paper:

> Siarkowski, M. et al, The non-Fourier image reconstruction method for the STIX instrument, Open Astronomy, Volume 29, Issue 1, pp.220-230, DOI: 10.1515/astro-2020-0022 ([ADS link](https://ui.adsabs.harvard.edu/abs/2020OAst...29..220S/abstract))

### Found a problem? Tell us!

# MARLINPy issues

MARLINPy is a project in development. User feedback is crucial for improvement of our code. If you encounter any issues using MARLINPy, we would greatly appreciate hearing from you.

- **[Click here to view a list of existing issues](https://github.com/ZFS-CBK/marlinpy/issues).**
- **[Click here to submit a new issue with MARLINPy](https://github.com/ZFS-CBK/marlinpy/issues/new).**


## Quickstart

No installation needed: open [a new Google Colab notebook](https://colab.new), paste this into a cell and run it:

```python
!pip install marlinpy

import marlinpy
from IPython.display import Image

marlinpy.marlin(
    request_id=2411061335,
    time_range=("2024-11-06T13:37:00", "2024-11-06T13:38:00"),
    energy_range=(25, 70),
    center=(-120, -420),
    size=80,
    output="flare",
)

Image("flare_preview.png")
```

It downloads the data of a flare, reconstructs it and shows the image. To download the FITS file, click the folder icon on the left panel.


## Installation

MARLIN is available as a classic Python package and does not require any non-standard installation steps. It needs Python 3.9 or newer:

```bash
pip install marlinpy
```

``pip`` installs the package into one particular Python installation or environment, and MARLIN is only visible there. If ``import marlinpy`` or the ``marlin`` command is not found, check that you activated the same environment in which you installed it. This command shows where the package is:

```bash
python -c "import marlinpy; print(marlinpy.__file__)"
```

The source code is available at [github.com/ZFS-CBK/marlinpy](https://github.com/ZFS-CBK/marlinpy). We recommend installing into a separate environment for MARLIN (not into the global Python), as shown below for each platform.


### Linux and macOS

Ubuntu 24.04 is used as an example; other distributions and macOS differ only in how Python is installed. Pick one of the variants below. All of them install MARLIN from PyPI.

#### venv

Install Python virtual environments (Ubuntu; on macOS, Python from [python.org](https://www.python.org/downloads/), Homebrew or Apple's Command Line Tools (``xcode-select --install``) already includes ``venv``):

```bash
sudo apt update
sudo apt install -y python3-venv
```

Create and activate the environment, then install:

```bash
# this needs to be done only once in your project directory
python3 -m venv venv
# this needs to be done every time before you resume work
. venv/bin/activate
# (venv) should appear before your command prompt
pip install marlinpy
```

Test if the program will load [using these instructions](#first-reconstruction).

#### conda

If you already use conda (from Anaconda or Miniconda):

```bash
conda create -n marlin python=3.11 -y
conda activate marlin
pip install marlinpy
```

Test if the program will load [using these instructions](#first-reconstruction).

#### uv

[uv](https://docs.astral.sh/uv/) installs Python itself, so no other setup is needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# this needs to be done only once in your project directory
uv venv
# this needs to be done every time before you resume work
. .venv/bin/activate
uv pip install marlinpy
```

Test if the program will load [using these instructions](#first-reconstruction).

### Windows

On Windows, the most common way scientists use Python is through the **Anaconda distribution**, which comes with its own package manager, the Spyder IDE, and Jupyter Notebook. The **uv** variant is a lighter alternative that needs only a terminal.

#### Anaconda + Spyder

1. Download and install **Anaconda Individual Edition** from:  
   [https://www.anaconda.com/download](https://www.anaconda.com/download)  
   → choose the **Windows 64-bit installer**.

2. Open the **Anaconda Navigator** (from the Start Menu).  

3. In Navigator, click **Environments → Create**, name it `marlin`, and choose Python 3.11.  

4. With the `marlin` environment selected, install **Spyder** by searching in the package list and clicking "Apply".  

5. Install marlinpy inside the same environment. Open **Anaconda Prompt** (from Start Menu) and run:

```bash
conda activate marlin
pip install marlinpy
```

6. Launch Spyder from Navigator with the `marlin` environment.  

Test the program inside Spyder by running:

```
!marlin --help
```

If Anaconda Navigator does not start, the same environment can be created in **Anaconda Prompt** alone:

```bash
conda create -n marlin python=3.11 -y
conda activate marlin
pip install marlinpy
```

Test if the program will load [using these instructions](#first-reconstruction).

#### uv

Open **PowerShell** and install [uv](https://docs.astral.sh/uv/), which installs Python itself:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart PowerShell, then create an environment in your project folder and install marlinpy:

```powershell
# this needs to be done only once in your project directory
uv venv
# this needs to be done every time before you resume work
.venv\Scripts\activate
uv pip install marlinpy
```

Test if the program will load [using these instructions](#first-reconstruction).


## First reconstruction

The examples below reconstruct a flare of 2024-11-06. You do not need to download anything by hand: MARLIN fetches the pixel data from the STIX archive, and the response and background files from the MARLIN server.

The STIX archive has more than one pixel data file covering this flare, so the examples choose one by its request ID. If you leave the ID out and only one file covers your time range, it is used. If there are several, they are listed with their IDs: the ``marlin`` command asks which one to use, and ``marlinpy.marlin()`` raises an error so that you can pass ``request_id``.

### In Python

This works in Jupyter Notebook, IPython, Spyder or a script:

```python
import marlinpy

data, hdr = marlinpy.marlin(
    request_id=2411061335,
    time_range=("2024-11-06T13:37:00", "2024-11-06T13:38:00"),
    energy_range=(25, 70),
    center=(-120, -420),
    size=80,
    output="flare",
)
```

To use a pixel data file you already have, pass ``filename="..."`` instead of ``request_id``.

### From the command line

```bash
marlin --request-id 2411061335 --time "2024-11-06T13:37:00" "2024-11-06T13:38:00" --center -120 -420 --size 80 --energy 25 70 --output flare
```

To use a pixel data file you already have, pass it as the first argument instead of ``--request-id``.

### Results

Both variants write these files to the current directory:

- ``flare_out.fits``: the image with its FITS header,
- ``flare_preview.png``: a plot of the image (turn it off with ``preview=False`` or ``--no-preview``),
- the downloaded pixel data file (a file already there is not downloaded again).

The response and background files are kept separately, in the [data directory](#data-directory).


## More examples

### Multiple time intervals or energy bands

Several images of the same file and field of view are faster when reconstructed in one run, because the response and the pixel data are loaded only once.

In Python, give lists. Item *i* of each list describes image *i*, and a list of one item is used for all images. ``marlin`` then returns a list of ``(data, hdr)``:

```python
results = marlinpy.marlin(
    request_id=2411061335,
    time_range=[
        ("2024-11-06T13:37:00", "2024-11-06T13:38:00"),
        ("2024-11-06T13:38:00", "2024-11-06T13:39:00"),
    ],
    energy_range=(25, 70),
    center=(-120, -420),
    size=80,
    output=["first_minute", "second_minute"],
)

for data, hdr in results:
    print(hdr["DATE-BEG"], data.max())
```

Energy bands work the same way, for example ``energy_range=[(6, 10), (25, 70)]``.

On the command line, repeat ``--time`` and/or ``--energy``. Output files get ``_0``, ``_1``, ... appended to the name:

```bash
marlin --request-id 2411061335 --time "2024-11-06T13:37:00" "2024-11-06T13:38:00" --center -120 -420 --size 80 --energy 15 25 --energy 25 50 --energy 50 84
```

### Finding the flare automatically

If you do not know where the flare is, MARLIN can search for it on the whole field of view and center the image on the brightest point. Give ``center="auto"``:

```python
data, hdr = marlinpy.marlin(
    request_id=2411061335,
    time_range=("2024-11-06T13:37:00", "2024-11-06T13:38:00"),
    energy_range=(25, 70),
    center="auto",
    size=80,
    output="flare_auto",
)
```

On the command line, use ``--auto-center`` instead of ``--center``:

```bash
marlin --request-id 2411061335 --time "2024-11-06T13:37:00" "2024-11-06T13:38:00" --size 80 --energy 25 70 --auto-center
```

The search uses a coarse (16 arcsec) response of the whole field. The first time it downloads about 800 MB. With several images (see above), the flare is located using their average, and all images share that center.

### Selecting pixels and grids

STIX detectors have two rows of large pixels (``TOP``, ``BOT``) and one of small pixels (``MID``). By default ``TOP`` and ``BOT`` are averaged. ``MID`` can only be used alone. You can also list the grids to use; by default grids finer than number 3 are left out.

```python
data, hdr = marlinpy.marlin(
    request_id=2411061335,
    time_range=("2024-11-06T13:37:00", "2024-11-06T13:38:00"),
    energy_range=(25, 70),
    center=(-120, -420),
    size=80,
    pixel_rows=("TOP",),
    grids=["10a", "10b", "10c", "9a", "9b", "9c", "8a", "8b", "8c"],
    output="top_coarse",
)
```

```bash
marlin --request-id 2411061335 --time "2024-11-06T13:37:00" "2024-11-06T13:38:00" --center -120 -420 --size 80 --energy 25 70 --pixel-rows TOP --grids 10a 10b 10c 9a 9b 9c 8a 8b 8c
```

### Other options

The number of iterations (``--iterations``, 200 by default), the background tables (``--background``), the response (``--transmission``) and the output name (``--output``) can be changed too. To print all options:

```bash
marlin --help
```

In Python, see ``help(marlinpy.marlin)``.

### Example script

[example.py](https://github.com/ZFS-CBK/marlinpy/blob/master/example.py) is a complete script that reconstructs the flare above and plots it. Use it as a starting point for your own analysis.

## Advanced topics

### Data directory

MARLIN requires response files and background files to perform image reconstruction. These files are downloaded automatically from server in Wrocław, Poland. Only sections of the response needed to reconstruct given ROI will be downloaded. The downloaded files will be reused for the future reconstructions. 

The files will be places and later loaded from the default file storage directory which is OS-dependent. On Linux, generally this will be ``/home/$USER/.local/share/MARLIN``. **Note that as more reconstructions are performed, and more segments of response are downloaded, the size of that directory will slowly increase.**

To download everything a reconstruction needs ahead of time (for example before working offline, or for a large region), add ``--pull-only`` to the ``marlin`` command: it downloads the files that are not stored yet and exits without reconstructing. In Python, ``marlinpy.fetch_transmission("grid_1arcsec_v1_bin8")`` downloads all tiles of a response version.

The location of data directory may be adjusted in two separate ways.

**Method 1.** In Python code, you may set it using ``marlin_resource_dir`` function:

```python
import marlinpy

marlinpy.marlin_resource_dir("/my/data/directory")
```

**Method 2.** To change the data directory globally, you may set the ``MARLIN_RESOURCE_DIR`` environment variable.

On Linux:

```bash
# add to /etc/environment
export MARLIN_RESOURCE_DIR="/my/data/directory"
```

On Windows:

1. **Open the Start Menu** → type **"Environment Variables"** -> click  
   **"Edit the system environment variables"**.
2. In the new window, click **"Environment Variables…"** at the bottom.
3. Under **User variables** (top section), click **New…**.
4. Fill in:
   - **Variable name:** `MARLIN_RESOURCE_DIR`
   - **Variable value:** `C:\my\data\directory`
5. Click **OK**, then **OK** again to close all windows.
6. **Restart your terminal** (Command Prompt, PowerShell, etc.)  
   so the change takes effect.



### Turning off the fast C library

MARLIN uses a fast C library for the computation. If you run into problems such as a crash during the reconstruction, turn it off by setting the environment variable ``FASTMARLIN=0``. The slower Python version is then used.

Linux and macOS:

```bash
export FASTMARLIN=0
```

Windows (PowerShell):

```powershell
$env:FASTMARLIN = "0"
```

In a notebook, run ``%env FASTMARLIN=0``.


## For developers

The best way to start working with MARLIN code is to clone the git repository:

```bash
git clone https://github.com/ZFS-CBK/marlinpy.git
```

Then install the package as editable version -- this pulls all dependencies but still lets you change the code and experiment with it:

```bash
cd marlinpy
python3 -m venv venv
. venv/bin/activate    # on Windows: venv\Scripts\activate
pip install -e .
```


## Development log

- **2026-12-11** Transition to Github, release on PyPi
- **2026-01-29** ``sunpy`` version was constrained to ``sunpy<7.1`` as versions 7.1 onwards caused issues with fetching STIX pointing.
