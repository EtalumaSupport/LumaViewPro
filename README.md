# LumaViewPro

LumaViewPro is an open-source fluorescence microscope control application written in Python. Sponsored by [Etaluma, Inc.](https://www.etaluma.com/), it provides a full-featured GUI and a Python API for controlling Etaluma Lumascope microscopes.

**Current version:** 4.0.0

<img width="1920" height="1038" alt="850System" src="https://github.com/user-attachments/assets/e402a4b3-ea5d-4f4b-847e-8dc5b9784ad0" />

## Hardware Overview

LumaViewPro controls the **Etaluma Lumascope** family of inverted fluorescence microscopes and Etaluma OEM optics modules.

### Microscope Models

Every shipped Lumascope is supported, the Classics (LS460, LS560, LS620, LS720) included: what each model has is the guide's [Supported Lumascopes](docs/api-guide.md#supported-lumascopes) table. Etaluma's OEM optics modules are configured per unit.

### Capabilities

- **LED Illumination** -- Up to 6 channels: three fluorescence channels, each named for its excitation (405 / 488 / 589 nm on the stock filterset); Brightfield, Phase Contrast, Darkfield; Luminescence mode
- **Motion Control** -- Motorized X/Y stage, Z focus, and 4-position objective turret (model-dependent)
- **Camera** -- Basler (pylon) or IDS (IDS peak) camera with 12-bit depth, configurable ROI, binning, gain, and exposure; on a Classic, its built-in camera

## Software Overview

- **GUI** with live image display, protocol editor, and full microscope controls
- **Protocol Engine** for automated multi-well, multi-channel, time-lapse, Z-stack, and video capture
- **Autofocus** with frame-based settling
- **Simulate Mode** -- run without hardware using `./run_simulate.sh` (`run_simulate.bat` on Windows), which the install script writes
- **API** -- the scope driven from Python through a `ScopeSession`, or over REST, with or without the GUI

To start using the API, from installing it to your first program on a simulated or a real scope, read [`getting-started.md`](docs/guide/getting-started.md). The API is documented in `docs/`: [`api-guide.md`](docs/api-guide.md), the guide, whose map says which of its files under [`docs/guide/`](docs/guide) a task loads; [`api-reference.md`](docs/api-reference.md), every member, generated from the code; and [`api_examples/`](docs/api_examples), a script per task with its REST twin. Plugins: [`plugin-tutorial.md`](docs/plugin-tutorial.md). A program that uses the API imports it from one module, `lumascope` (`from lumascope import ScopeSession`), and is run with the Python the install scripts set up, from any folder.

## Getting Started

The easiest way to run LumaViewPro is to use the Windows installer, which includes the application, camera driver, and all dependencies. Download the latest release from the [GitHub Releases](https://github.com/EtalumaSupport/LumaViewPro/releases) page.

To run from source on any platform (Windows, macOS, or Linux), use the install scripts or follow the manual instructions below.

## Troubleshooting

**"No camera found" or camera not detected**
- Make sure the camera's SDK is installed: Basler pylon for a Basler camera, IDS peak for an IDS camera (the Windows installer includes Basler pylon, not IDS peak; for IDS peak, and for source installs, download from [Basler](https://docs.baslerweb.com/pylon-software-suite) or [IDS](https://en.ids-imaging.com/ids-peak.html))
- Verify the camera is connected via USB 3.0 (not USB 2.0)
- On Linux, check that your user is in the `dialout` group: `groups $USER`

**"Python not found" or wrong version**
- LumaViewPro requires Python 3.12 or 3.13
- On Windows, make sure "Add python.exe to PATH" was checked during installation
- On macOS/Linux, try `python3 --version` to check your installed version

**Application crashes on startup**
- Try running from the command line to see error messages: `venv/bin/python lumaviewpro_qt.py` (`venv\Scripts\python lumaviewpro_qt.py` on Windows)
- Try simulate mode to rule out hardware issues: the same command with `--simulate`

**`objc[...]: Class ... is implemented in both` lines on macOS**
- Noise from two packages each carrying a copy of the same library; nothing fails because of them. Why they are there and why they stay: [Getting started](docs/guide/getting-started.md#2-check-the-install)

**Permission denied on Linux (serial port)**
```bash
sudo usermod -a -G dialout $USER
# Log out and back in
```

## Support

To report bugs or request features, please open an issue on [GitHub Issues](https://github.com/EtalumaSupport/LumaViewPro/issues). Please include your LumaViewPro version and, if possible, attach a zipped copy of your logs folder:
- **Windows (installed):** `Documents\LumaViewPro {version}\logs\`
- **Running from source:** `logs\` in the LumaViewPro folder

## Requirements (running from source)

- **Python**: 3.12 or 3.13
- **Camera SDK**: [Basler pylon](https://docs.baslerweb.com/pylon-software-suite) for a Basler camera, [IDS peak](https://en.ids-imaging.com/ids-peak.html) for an IDS camera (Basler pylon is included in the Windows installer; IDS peak is installed separately, as is either SDK when running from source)
- **OS**: Windows 10/11, macOS, Linux (see note below)

**macOS note:** the pypylon 26.11 wheels LumaViewPro pins need macOS 14 (Sonoma) or later, on Apple Silicon or Intel. IDS cameras are not supported on macOS: the IDS peak Python packages are pinned for Windows and Linux only. Check the [Basler pylon page](https://www.baslerweb.com/en-us/software/pylon/) for the latest compatibility information.

## Installation from Source

### Get the Source

**Download the ZIP (the easy way).** On [the GitHub page](https://github.com/EtalumaSupport/LumaViewPro), pick the branch (or a release on the [Releases](https://github.com/EtalumaSupport/LumaViewPro/releases) page), then **Code > Download ZIP**, and unzip it. The folder it unpacks to is named for what you downloaded: `LumaViewPro-main`, `LumaViewPro-` and the branch's name, or the release's tag. On Windows, Extract All puts it inside a folder of the same name; the LumaViewPro folder is the inner one, the one holding `lumaviewpro_qt.py`. To update, download the new ZIP and install it the same way ([Updating](#updating)).

**Or clone it with Git**, which updates with `git pull`:
```bash
git clone https://github.com/EtalumaSupport/LumaViewPro.git
```
(add `-b <branch>` for a branch other than `main`). Either way, the folder holding `lumaviewpro_qt.py` is the LumaViewPro folder every command below runs in.

### Quick Install

Install scripts are provided in the `scripts/` folder. They check your Python version, install all dependencies, and make the API (`lumascope`) importable by the Python they installed into:

| Platform | Script | Usage |
|----------|--------|-------|
| Windows | `scripts\install_windows.bat` | Double-click or run from Command Prompt |
| macOS | `scripts/install_mac.sh` | `bash scripts/install_mac.sh` |
| Linux | `scripts/install_linux.sh` | `bash scripts/install_linux.sh` |

Each script installs into a virtual environment, the `venv` folder in the LumaViewPro folder, and writes the run script that starts LumaViewPro with its Python (`run.bat` on Windows, `run.sh` on macOS and Linux). Another program's `pip install` cannot change LumaViewPro's packages there, and LumaViewPro's versions change no other program's packages. To run your own program or the REST server with that Python, use `venv\Scripts\python` on Windows and `venv/bin/python` on macOS and Linux.

**Note:** The camera SDK (Basler pylon, or IDS peak for an IDS camera) must still be installed separately -- see platform instructions below.

### Manual Install: Windows

1. **Install Python 3.12 or 3.13** from [python.org](https://www.python.org/downloads/)
   (its newest Python is offered first; a newer one is refused)
   - Check "Add python.exe to PATH"
   - Check "Install launcher for all users"
   - Click "Install Now"
   - Restart your computer after installation

2. **Install camera SDK**
   - [Basler Pylon](https://docs.baslerweb.com/pylon-software-suite)
   - [IDS Peak](https://en.ids-imaging.com/ids-peak.html) (if using an IDS camera)

3. **Get the source**, as a ZIP or with Git ([Get the Source](#get-the-source))

4. **Install Python dependencies**
   - Open Command Prompt and navigate to the LumaViewPro folder:
   ```
   cd path\to\LumaViewPro
   python -m venv venv
   venv\Scripts\python -m pip install -r requirements.txt
   venv\Scripts\python scripts\install_lumascope_pth.py
   ```

   The second line makes the virtual environment `venv`, as the install script does; the fourth makes the API (`lumascope`) importable by its Python.

5. **Run LumaViewPro**
   ```
   venv\Scripts\python lumaviewpro_qt.py
   ```

### Manual Install: macOS

1. **Install Python 3.12 or 3.13**
   - Download from [python.org](https://www.python.org/downloads/macos/), or:
   ```bash
   brew install python@3.13
   ```
   To profile LumaViewPro or dump the stacks of a hung one on a Mac
   (`tools/profiling/`, py-spy, austin), start it from a Homebrew Python:
   macOS refuses a profiler's attach, even under `sudo`, to the python.org
   build, which is signed with the hardened runtime.

2. **Install camera SDK**
   - [Basler Pylon for macOS](https://docs.baslerweb.com/pylon-software-suite)
   - For an LS560, LS620 or LS720, nothing extra: the USB library comes with the Python requirements.

3. **Get the source**, as a ZIP or with Git ([Get the Source](#get-the-source)), and change to its folder:
   ```bash
   cd LumaViewPro     # the folder holding lumaviewpro_qt.py
   ```

4. **Install Python dependencies** into a virtual environment, `venv`, as the install script does:
   ```bash
   python3 -m venv venv
   venv/bin/python -m pip install -r requirements.txt
   venv/bin/python scripts/install_lumascope_pth.py
   ```

   The first line makes `venv` (with `python3` 3.12 or 3.13; name `python3.13` if `python3` is another); the third makes the API (`lumascope`) importable by its Python.

5. **Run LumaViewPro**
   ```bash
   venv/bin/python lumaviewpro_qt.py
   ```

### Manual Install: Linux

1. **Install Python 3.12 or 3.13 and system dependencies**

   Ubuntu/Debian:
   ```bash
   sudo apt-get update
   sudo apt-get install python3 python3-pip python3-venv
   ```

   Fedora:
   ```bash
   sudo dnf install python3 python3-pip
   ```

   The window is Qt's, which needs these system libraries (on Arch, the
   install script names them):
   ```bash
   # Ubuntu/Debian
   sudo apt-get install libegl1 libgl1 libdbus-1-3 libfontconfig1 libfreetype6 libglib2.0-0 \
     libx11-6 libx11-xcb1 libxkbcommon0 libxkbcommon-x11-0 \
     libxcb-cursor0 libxcb-glx0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
     libxcb-randr0 libxcb-render0 libxcb-render-util0 libxcb-shape0 libxcb-shm0 \
     libxcb-sync1 libxcb-util1 libxcb-xfixes0 libxcb-xkb1 \
     libwayland-client0 libwayland-cursor0 libwayland-egl1

   # Fedora
   sudo dnf install libglvnd-egl libglvnd-glx dbus-libs fontconfig freetype glib2 \
     libX11 libX11-xcb libxkbcommon libxkbcommon-x11 libxcb \
     xcb-util xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil \
     xcb-util-wm libwayland-client libwayland-cursor libwayland-egl
   ```

2. **Install camera SDK**
   - [Basler Pylon for Linux](https://docs.baslerweb.com/pylon-software-suite)
   - [IDS Peak for Linux](https://en.ids-imaging.com/ids-peak.html) (if using an IDS camera)

3. **Get the source**, as a ZIP or with Git ([Get the Source](#get-the-source)), and change to its folder:
   ```bash
   cd LumaViewPro     # the folder holding lumaviewpro_qt.py
   ```

4. **Install Python dependencies** into a virtual environment, `venv`, as the install script does:
   ```bash
   python3 -m venv venv
   venv/bin/python -m pip install -r requirements.txt
   venv/bin/python scripts/install_lumascope_pth.py
   ```

   The first line makes `venv` (with `python3` 3.12 or 3.13; name `python3.13` if `python3` is another); the third makes the API (`lumascope`) importable by its Python.

5. **USB device permissions** (required for microscope communication)
   ```bash
   sudo usermod -a -G dialout $USER
   # Log out and back in for the change to take effect
   ```

6. **Run LumaViewPro**
   ```bash
   venv/bin/python lumaviewpro_qt.py
   ```

## Development

To run the test suite or build release packages, install the development dependencies:

```bash
venv/bin/python -m pip install -r requirements-dev.txt
venv/bin/python -m pytest tests/
```

## Updating

**Windows installer:** Download and run the latest installer from the [GitHub Releases](https://github.com/EtalumaSupport/LumaViewPro/releases) page.

**From source (git):** pull, then re-run your platform's install script (see [Quick Install](#quick-install)), which updates the packages to the versions `requirements.txt` pins:
```bash
cd LumaViewPro
git pull
bash scripts/install_mac.sh        # or scripts/install_linux.sh; on Windows, scripts\install_windows.bat
```

**From source (ZIP):** Download and extract the latest version from GitHub and run the install script in its folder, so the packages are the new copy's pins and the API imported is the new copy's.

A source run whose installed packages are not the ones `requirements.txt` pins does not start: it names each package, the version installed and the version pinned, and the command that fixes it.

`requirements.txt` states the exact version of every package an install puts in place, the ones LumaViewPro's packages pull in included, so every install of a commit is the same. It is generated: the file edited by hand is `requirements.in`, which names each package LumaViewPro needs at the lowest version it accepts, and `python tools/lock_requirements.py` (with the development requirements installed) makes `requirements.txt`, `requirements-build.txt` and `requirements-dev.txt` from it and the other two `.in` files. Commit the `.in` and `.txt` files together; `python tools/lock_requirements.py --upgrade` moves every package to its newest release the `.in` files allow.

## License

Copyright 2023-2026, Etaluma, Inc. MIT License. See [docs/LICENSE](docs/LICENSE) for details.

**Third-party dependencies:** LumaViewPro bundles and uses software under several licenses. Full per-library attribution, license texts, and upstream source pointers are in [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md). Summary:

- **Permissive (MIT / BSD / Apache-2.0):** Kivy, NumPy, SciPy, pandas, scikit-image, OpenCV, Matplotlib, tifffile, imagecodecs, pyserial, psutil — all compatible with LVP's MIT license.
- **LGPL-3.0-or-later (FFmpeg via PyAV), with GPL-2.0-or-later x264 and x265:** The video I/O path links dynamically against FFmpeg's shared libraries, bundled alongside the application in PyAV's stock wheels, which are built with x264 and x265; MP4 recordings are encoded with x264. FFmpeg source is available at https://ffmpeg.org/download.html; the license texts are in `docs/licenses/` (`LICENSE.LGPL-3.0.txt`, `LICENSE.GPL-3.0.txt`, `LICENSE.GPL-2.0.txt`).
- **Proprietary camera SDKs (Basler pylon, IDS peak):** The runtime libraries ship inside the `pypylon` and `ids-peak` wheels: the pylon runtime is Basler's (the `pypylon` wrapper is BSD-3-Clause), and the `ids-peak` packages are under IDS's license terms. The Windows installer carries Basler's USB camera driver, as Basler ships it, and adds it to Windows; IDS's driver is installed by IDS's own installer. Each is under its vendor's EULA.
