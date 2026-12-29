# LumaViewPro — Third-Party Notices

LumaViewPro is distributed under the MIT License (see `docs/LICENSE`). It bundles and uses software from the third parties listed below. Each entry identifies the component, the license under which it is distributed, and the upstream source. License texts for the common license families are provided in `docs/licenses/`.

This NOTICE file is maintained by Etaluma, Inc. in accordance with Apache-2.0 §4(d) and comparable attribution requirements from BSD, LGPL, GPL and the other licenses that apply to bundled components.

**Last updated**: 2026-12-28 (for LumaViewPro 4.1.0). The package list is every package the Windows build installs from `requirements-build.txt`, except the build tools (PyInstaller, pyinstaller-hooks-contrib, altgraph, pefile, pywin32-ctypes, macholib). Versions are not listed: each installed package's exact version and its own license files are in its `<name>-<version>.dist-info` folder in the installation folder.
**Regenerating**: For each package `requirements-build.txt` pins for Windows, read the license its Windows wheel declares (`pip download --no-deps --platform win_amd64 --only-binary=:all: <name>==<pin>`, then the wheel's `METADATA` and its license files). Then list the libraries inside each wheel (its `.dll` files and what is linked into them): each is named below, or by a license file the wheel carries.

---

## Bundled Python packages (pip-installed and shipped inside the application folder)

| Package | License | Upstream |
|---|---|---|
| Kivy | MIT | https://kivy.org/ |
| kivy-deps (sdl2, glew, angle) | zlib (sdl2) / MIT (glew, angle) | https://www.libsdl.org/ |
| NumPy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://numpy.org/ |
| SciPy | BSD-3-Clause | https://scipy.org/ |
| Matplotlib | Matplotlib License (PSF-based, BSD-compatible) | https://matplotlib.org/ |
| pandas | BSD-3-Clause | https://pandas.pydata.org/ |
| scikit-image | BSD-3-Clause | https://scikit-image.org/ |
| opencv-python-headless | Apache-2.0 | https://opencv.org/ |
| tifffile | BSD-3-Clause | https://github.com/cgohlke/tifffile |
| imagecodecs | BSD-3-Clause (wrapper) | https://github.com/cgohlke/imagecodecs |
| pyserial | BSD-3-Clause | https://github.com/pyserial/pyserial |
| mpremote | MIT | https://github.com/micropython/micropython |
| psutil | BSD-3-Clause | https://github.com/giampaolo/psutil |
| platformdirs | MIT | https://github.com/platformdirs/platformdirs |
| pypylon | BSD-3-Clause (the wrapper; the wheel's metadata declares Other/Proprietary). It carries the Basler pylon runtime, below. | https://github.com/basler/pypylon |
| ids-peak | IDS license terms (proprietary) | https://pypi.org/project/ids-peak/ |
| ids-peak-ipl | IDS license terms (proprietary) | https://pypi.org/project/ids-peak-ipl/ |
| PyAV (`av`) | BSD-3-Clause wrapper over FFmpeg (the libraries inside its wheel are listed below) | https://github.com/PyAV-Org/PyAV |
| FastAPI | MIT | https://github.com/fastapi/fastapi |
| uvicorn | BSD-3-Clause | https://github.com/Kludex/uvicorn |
| pydantic | MIT | https://github.com/pydantic/pydantic |
| Starlette | BSD-3-Clause | https://github.com/Kludex/starlette |
| PySide6 (`pyside6-essentials`) | LGPL-3.0-only, chosen from its LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only (see Qt below) | https://code.qt.io/cgit/pyside/pyside-setup.git/ |
| Shiboken6 | LGPL-3.0-only, chosen from the same three; the binding library PySide6 runs on | https://code.qt.io/cgit/pyside/pyside-setup.git/ |
| pyusb | BSD-3-Clause | https://github.com/pyusb/pyusb |
| libusb1 (python-libusb1) | LGPL-2.1-or-later | https://github.com/vpelletier/python-libusb1 |
| annotated-doc | MIT | https://github.com/fastapi/annotated-doc |
| annotated-types | MIT | https://github.com/annotated-types/annotated-types |
| AnyIO | MIT | https://github.com/agronholm/anyio |
| certifi | MPL-2.0 (shipped unmodified; source at the upstream) | https://github.com/certifi/python-certifi |
| charset-normalizer | MIT | https://github.com/jawah/charset_normalizer |
| Click | BSD-3-Clause | https://github.com/pallets/click |
| contourpy | BSD-3-Clause | https://github.com/contourpy/contourpy |
| cycler | BSD-3-Clause | https://github.com/matplotlib/cycler |
| Docutils | Public Domain, with files under BSD-2-Clause (its one GPL-3.0 file, an Emacs mode, is not in the wheel) | https://docutils.sourceforge.io/ |
| filetype | MIT | https://github.com/h2non/filetype.py |
| fontTools | MIT | https://github.com/fonttools/fonttools |
| h11 | MIT | https://github.com/python-hyper/h11 |
| idna | BSD-3-Clause | https://github.com/kjd/idna |
| ids-peak-common | IDS license terms (proprietary); installed with ids-peak | https://pypi.org/project/ids-peak-common/ |
| imageio | BSD-2-Clause | https://github.com/imageio/imageio |
| Kivy-Garden | MIT | https://github.com/kivy-garden/garden |
| kiwisolver | BSD-3-Clause | https://github.com/nucleic/kiwi |
| lazy-loader | BSD-3-Clause | https://github.com/scientific-python/lazy-loader |
| NetworkX | BSD-3-Clause | https://networkx.org/ |
| opentelemetry-api | Apache-2.0 | https://github.com/open-telemetry/opentelemetry-python |
| packaging | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| Pillow | MIT-CMU | https://python-pillow.org/ |
| pydantic-core | MIT | https://github.com/pydantic/pydantic |
| Pygments | BSD-2-Clause | https://pygments.org/ |
| pyparsing | MIT | https://github.com/pyparsing/pyparsing |
| pypiwin32 | (no code of its own: it installs pywin32) | https://github.com/mhammond/pywin32 |
| python-dateutil | BSD-3-Clause | https://github.com/dateutil/dateutil |
| pywin32 | PSF-2.0 | https://github.com/mhammond/pywin32 |
| Requests | Apache-2.0 | https://github.com/psf/requests |
| setuptools | MIT | https://github.com/pypa/setuptools |
| typing_extensions | PSF-2.0 | https://github.com/python/typing_extensions |
| typing-inspection | MIT | https://github.com/pydantic/typing-inspection |
| tzdata | Apache-2.0 | https://github.com/python/tzdata |
| urllib3 | MIT | https://github.com/urllib3/urllib3 |

The IDS license terms permit distributing the IDS software only in products that operate with IDS cameras. Each ids-peak wheel carries those terms (`LICENSE`) and the licenses of the open-source components inside it (`third_party_licenses.txt`, `third_party_copyrights.txt`; ids-peak's GenICam licenses under `genicam/`). The installation carries them where the wheels put them: `ids_peak-<version>.dist-info/licenses/`, and the same for `ids_peak_ipl`, in the installation folder.

## C / C++ libraries bundled inside the imagecodecs wheel

These libraries are statically or dynamically linked into `imagecodecs` and are shipped inside the application. All are distributed under permissive licenses; see `docs/licenses/` for the license text families.

| Library | License | Upstream |
|---|---|---|
| libjpeg-turbo / libjpeg | BSD-3-Clause / IJG | https://libjpeg-turbo.org/ |
| libtiff | libtiff (BSD-like) | http://www.libtiff.org/ |
| libpng | PNG Reference Library License v2 (BSD-like) | http://www.libpng.org/pub/png/libpng.html |
| zlib | zlib License (BSD-like) | https://www.zlib.net/ |
| libwebp | BSD-3-Clause | https://developers.google.com/speed/webp |
| OpenJPEG | BSD-2-Clause | https://www.openjpeg.org/ |
| Zstandard (zstd) | BSD-3-Clause | https://github.com/facebook/zstd |
| XZ Utils / liblzma | 0BSD / Public Domain | https://tukaani.org/xz/ |
| c-blosc / c-blosc2 | BSD-3-Clause | https://github.com/Blosc/c-blosc |
| Snappy | BSD-3-Clause | https://github.com/google/snappy |
| Brotli | MIT | https://github.com/google/brotli |
| JPEG XL / libjxl (if enabled) | BSD-3-Clause | https://github.com/libjxl/libjxl |

**Authoritative per-build list**: the imagecodecs wheel carries each codec's license text in its `imagecodecs/licenses/` folder, and the installation carries that folder, in the installation folder; the wrapper's own license is in `imagecodecs-<version>.dist-info/licenses/`.

## C / C++ libraries bundled inside the PyAV wheel

PyAV's Windows wheel is shipped unmodified. Its `av.libs/` folder holds FFmpeg, x264 and x265 (under "Bundled binaries" below) and the libraries here, which FFmpeg runs on. The wheel carries no license text for them: the texts and copyright notices are in `docs/licenses/LICENSE.pyav-libraries.txt`, and the LGPL's and GPL's in their own files beside it. The DLLs are separate files, each user-replaceable.

| Library | License | Upstream | Where it is |
|---|---|---|---|
| dav1d | BSD-2-Clause | https://code.videolan.org/videolan/dav1d | `libdav1d` DLL |
| FreeType | FreeType License (FTL), chosen from its FTL OR GPL-2.0-or-later | https://freetype.org/ | `libfreetype` DLL |
| FriBidi | LGPL-2.1-or-later | https://github.com/fribidi/fribidi | `libfribidi` DLL |
| HarfBuzz | MIT-Modern-Variant ("Old MIT") | https://github.com/harfbuzz/harfbuzz | `libharfbuzz` DLL |
| GNU libiconv | LGPL-2.1-or-later | https://www.gnu.org/software/libiconv/ | `libiconv` DLL |
| LAME (`libmp3lame`, the fork `bwlame` 4.1.0) | LGPL-2.0-or-later | https://lame.sourceforge.io/ | Linked into FFmpeg's `avcodec` DLL |
| libass | ISC | https://github.com/libass/libass | Linked into FFmpeg's `avfilter` DLL |
| libunibreak | Zlib | https://github.com/adah1972/libunibreak | `libunibreak` DLL |
| libvmaf | BSD-2-Clause-Patent | https://github.com/Netflix/vmaf | `libvmaf` DLL |
| libvpl | MIT | https://github.com/intel/libvpl | `libvpl` DLL |
| libvpx | BSD-3-Clause | https://github.com/webmproject/libvpx | `libvpx` DLL |
| libwebp and libsharpyuv | BSD-3-Clause | https://github.com/webmproject/libwebp | `libwebp`, `libwebpmux` and `libsharpyuv` DLLs |
| Opus | BSD-3-Clause | https://opus-codec.org/ | `libopus` DLL |
| SVT-AV1 | BSD-3-Clause-Clear, parts BSD-2-Clause, with the Alliance for Open Media Patent License 1.0 | https://gitlab.com/AOMediaCodec/SVT-AV1 | `libSvtAv1Enc` DLL |
| zlib | Zlib | https://www.zlib.net/ | `libz` DLL |
| GCC runtime libraries (libgcc, libstdc++) | GPL-3.0-or-later WITH GCC-exception-3.1 | https://gcc.gnu.org/ | `libgcc_s_seh` and `libstdc++` DLLs |
| winpthreads, from mingw-w64 | MIT AND BSD-3-Clause | https://www.mingw-w64.org/ | `libwinpthread` DLL |
| NVIDIA codec headers and AMD AMF headers | MIT | https://github.com/FFmpeg/nv-codec-headers and https://github.com/GPUOpen-LibrariesAndSDKs/AMF | Compiled into FFmpeg's DLLs |

## C / C++ libraries inside the other wheels

- **opencv-python-headless**: `cv2/opencv_videoio_ffmpeg4140_64.dll` is a second FFmpeg, LGPL-2.1-or-later, with libvpx (BSD-3-Clause) and libaom (BSD-2-Clause) linked into it; it is a separate file, user-replaceable per the LGPL. Its license, and those of the libraries linked into OpenCV itself, are in the wheel's `LICENSE-3RD-PARTY.txt`, which the installation carries in OpenCV's `dist-info` folder.
- **NumPy and SciPy**: beside OpenBLAS (below), their OpenBLAS DLLs hold LAPACK (BSD-3-Clause-Open-MPI) and the GCC runtime library (GPL-3.0-or-later WITH GCC-exception-3.1). Their own license files name both.
- **Pillow, Matplotlib and pandas**: the libraries linked into them are named, with their license texts, in each package's own license files.
- **Microsoft's Visual C++ runtime** is also inside the NumPy, pandas, pypylon, PySide6 and Shiboken6 wheels (`msvcp140*.dll`, `vcruntime140*.dll`, `concrt140.dll` and others), as each project redistributes it, under Microsoft's terms for its redistributable files.

## Bundled web files (not pip-installed)

The REST server's interactive reference (`/docs`) is served from files kept in the source, at `src/_lumascope/rest/swagger_ui/`, unmodified from the package's release:

| Component | License | Upstream | Files |
|---|---|---|---|
| swagger-ui-dist | Apache-2.0 | https://github.com/swagger-api/swagger-ui | `swagger-ui-bundle.js`, `swagger-ui.css`, `favicon-32x32.png` |

Its NOTICE: "swagger-ui. Copyright 2020-2021 SmartBear Software Inc." The bundle carries the components its build compiled in, each under the license its own notice names: MIT (React and others), BSD-3-Clause (ieee754), and Apache-2.0 for DOMPurify, which is dual-licensed with MPL-2.0; their notices are in `docs/licenses/LICENSE.swagger-ui-bundle.txt`.

## Bundled fonts (not pip-installed)

The Qt window draws its words in Roboto, the face Kivy draws in (the copy Kivy 2.3.1 ships), and the panels' section and channel headers in Inter. Both are kept in the source at `data/fonts/`, unmodified:

| Font | Version | License | Upstream | Files |
|---|---|---|---|---|
| Roboto Regular | 2.001101 | Apache-2.0 | https://github.com/googlefonts/roboto | `Roboto-Regular.ttf` |
| Inter Medium | 4.1 | OFL-1.1 | https://github.com/rsms/inter | `Inter-Medium.ttf` |

Roboto's notice: "Copyright 2011 Google Inc. All Rights Reserved." Inter's: "Copyright (c) 2016 The Inter Project Authors (https://github.com/rsms/inter)"; its license text is `docs/licenses/LICENSE.OFL-1.1.txt`.

## Bundled binaries (not pip-installed)

These ship inside the application folder after PyInstaller builds the Windows installer:

| Binary | License | Upstream | How it's bundled |
|---|---|---|---|
| FFmpeg shared libraries (`avcodec`, `avdevice`, `avfilter`, `avformat`, `avutil`, `swscale`, `swresample`) | LGPL-3.0-or-later | https://ffmpeg.org/download.html | Dynamically linked from PyAV. LumaViewPro ships PyAV's stock PyPI wheels, whose FFmpeg is configured with `--enable-version3` (so `avutil` reports "LGPL version 3 or later") and with `--enable-libx264 --enable-libx265`; the wheels' build configuration is https://github.com/PyAV-Org/pyav-ffmpeg. DLLs live in the application's `av.libs/` folder and are user-replaceable per the LGPL. |
| x264 (`libx264`) | GPL-2.0-or-later | https://www.videolan.org/developers/x264.html | Bundled in PyAV's wheels and linked by FFmpeg; LumaViewPro encodes its MP4 recordings with it. |
| x265 (`libx265`) | GPL-2.0-or-later | https://www.videolan.org/developers/x265.html | Bundled in PyAV's wheels and linked by FFmpeg; LumaViewPro does not encode with it. |
| SDL2 + SDL2_image / SDL2_mixer / SDL2_ttf | zlib license | https://www.libsdl.org/ | Bundled via `kivy_deps.sdl2` and included in the PyInstaller `.spec` via `Tree(sdl2.dep_bins)`. See `docs/licenses/LICENSE.*.txt` for each sub-component. |
| GLEW | Modified BSD / MIT | http://glew.sourceforge.net/ | Bundled via `kivy_deps.glew`. |
| Qt 6 (`Qt6Core.dll`, `Qt6Gui.dll`, `Qt6Widgets.dll` and the others beside them, with Qt's plugins), Copyright (C) The Qt Company Ltd. and other contributors | LGPL-3.0-only | https://code.qt.io/cgit/qt/ (releases: https://download.qt.io/official_releases/qt/) | In the builds that install the Qt window. Shipped unmodified inside the PySide6 wheel and dynamically linked by it, as separate files in the installation's `PySide6/` folder; PySide6's and Shiboken6's compiled modules and their own Python files are separate files too, in `PySide6/` and `shiboken6/`, so each is user-replaceable per the LGPL. The third-party code inside Qt (FreeType, HarfBuzz, libpng, libjpeg-turbo, PCRE2, zlib and others) is listed by module, each with its license and copyright notice, at https://doc.qt.io/qt-6/licenses-used-in-qt.html. The license texts are `docs/licenses/LICENSE.LGPL-3.0.txt` and `LICENSE.GPL-3.0.txt`; the `LicenseRef-Qt-Commercial.txt` those `dist-info` folders hold is The Qt Company's alternative, which LumaViewPro does not use. |
| Mesa llvmpipe (`opengl32sw.dll`), Copyright (C) 1999-2007 Brian Paul | MIT, with a part under the Boost Software License 1.0 | https://www.mesa3d.org/ | Qt's software OpenGL renderer, shipped inside the PySide6 wheel in the builds that install the Qt window; its notices: https://doc.qt.io/qt-6/qt-attribution-llvmpipe.html. |
| OpenBLAS | BSD-3-Clause | https://www.openblas.net/ | Bundled inside NumPy/SciPy wheels. |
| Basler pylon runtime (`PylonBase`, `PylonUtility`, the USB and GigE transport layers, the GenICam `GenApi` / `GCBase` libraries) | Proprietary, Basler's: the wheel's metadata declares Other/Proprietary and it carries no license text for them | https://www.baslerweb.com/pylon | Shipped inside the pypylon wheel and collected with it. |
| IDS peak libraries (`ids_peak.dll`, `ids_peak_ipl.dll`, their GenICam libraries and TBB) | IDS license terms (proprietary); the open-source components' licenses as each wheel lists them | https://en.ids-imaging.com/ids-peak.html | Shipped inside the two ids-peak wheels, each collected whole. |
| libusb-1.0 (`libusb-1.0.dll` / `.dylib` / `.so`) | LGPL-2.1-or-later | https://libusb.info/ | The USB library the Lumascope Classic (LS460, LS560, LS620, LS720) drivers run on, through pyusb and python-libusb1. libusb 1.0.30 modified by Etaluma, Inc. on 2026-11-25: libusb PR #1967 applied, which makes the Windows isochronous path report every transfer's end to its caller, and the build named `-etaluma.1`. Shipped in the application's `_lumascope/drivers/libusb_windows/` folder and loaded at run time, so it is user-replaceable per LGPL §6; its source is libusb's `v1.0.30` tag with the two patch files in the installation's `docs/licenses/` applied. |
| The Python runtime (`python313.dll` and the standard library) | PSF-2.0, with the licenses of the libraries its Windows build links (bzip2, libffi, OpenSSL), as its license file states them | https://www.python.org/ | The interpreter the build runs on, collected by PyInstaller. Its own license file, copied whole at each build, is `docs/licenses/LICENSE.Python.txt`. |
| Tcl/Tk 8.6 (its libraries and script library) | Tcl/Tk license (BSD-style) | https://www.tcl-lang.org/ | Part of the Python runtime, collected with tkinter (the file pickers and the start-up splash). Its terms are in `docs/licenses/LICENSE.Python.txt`. |
| Microsoft Visual C++ runtime (`vcruntime140.dll`, `vcruntime140_1.dll`) | Microsoft Distributable Code | https://learn.microsoft.com/cpp/windows/redistributing-visual-cpp-files | Copied at the build from the build host's System32, where the Visual C++ Redistributable installs them; the runtime's other libraries come from the Redistributable the installer runs. The terms the Python runtime carries it under are in `docs/licenses/LICENSE.Python.txt`. |
| MMDevice, Micro-Manager's device library, Copyright (c) 2007, Regents of the University of California | BSD-3-Clause | https://github.com/micro-manager/mmCoreAndDevices | Compiled into Etaluma's Micro-Manager device adapter, `mmgr_dal_Etaluma.dll`, shipped in the installation's `docs/guide/micromanager/` folder; its license text is `docs/licenses/LICENSE.BSD-3-Clause.txt`, under the copyright notice in this row. |

## Bundled firmware for the microscope's boards (not pip-installed)

LumaViewPro carries the MicroPython image a motor board's firmware update puts on the board, at `data/firmware/`, unmodified as micropython.org publishes it:

| Component | Version | License | Upstream | Files |
|---|---|---|---|---|
| MicroPython for the Raspberry Pi Pico | 1.29.0 | MIT | https://micropython.org/download/RPI_PICO/ | `RPI_PICO-20260824-v1.29.0.uf2` |

MicroPython's notice: "Copyright (c) 2013-2026 Damien P. George". Its port for this board builds in these components, each under its own license:

| Component | License | Notice |
|---|---|---|
| Raspberry Pi Pico SDK | BSD-3-Clause | Copyright 2020 (c) 2020 Raspberry Pi (Trading) Ltd. |
| TinyUSB | MIT | Copyright (c) 2012-2026, hathach (tinyusb.org) |
| littlefs | BSD-3-Clause | Copyright (c) 2022, The littlefs authors. Copyright (c) 2017, Arm Limited. All rights reserved. |
| FatFs (`oofatfs`) | BSD-1-Clause | Copyright (C) 2018, ChaN, all right reserved. |
| uzlib | Zlib | Copyright (c) 2003 by Joergen Ibsen / Jibz. Copyright (c) 2014-2018 by Paul Sokolovsky. Copyright (c) 2023 by Jim Mussared |
| Mbed TLS | Apache-2.0, chosen from its Apache-2.0 OR GPL-2.0-or-later | Copyright The Mbed TLS Contributors |

MicroPython's own list of what its source tree holds, with each part's license, is https://github.com/micropython/micropython/blob/v1.29.0/LICENSE. The license texts are in `docs/licenses/`, except FatFs's, whose one condition is on its source code.

## Basler's USB camera driver, carried by the installer

The Windows installer carries Basler's USB camera driver package, unmodified, as Basler ships it in its USB camera driver MSI, and adds it to Windows' driver store, redistributed with Basler's permission:

| Component | License | Upstream |
|---|---|---|
| Basler USB camera driver (`plnu3v.inf`, `plnu3v.sys`, `plnu3v.cat`, `PylonUsbRes.dll`) | Proprietary (Basler EULA) | https://docs.baslerweb.com/pylon-software-suite |
| Windows Driver Framework co-installer (`WdfCoInstaller01009.dll`), which the driver package installs with | Microsoft's, a redistributable of the Windows Driver Kit | https://learn.microsoft.com/windows-hardware/drivers/wdf/ |

## Installed by their own installers

The IDS camera driver is installed by IDS's own installer, under its EULA. The runtime libraries LumaViewPro calls are not installed this way: they ship inside the pypylon and ids-peak wheels, above.

| SDK | License | Upstream |
|---|---|---|
| IDS Peak SDK | Proprietary (IDS EULA) | https://en.ids-imaging.com/ids-peak.html |

The Windows Bundle installer *chains*, when the build has it, the IDS peak runtime installer, run silently.

---

## LumaViewPro copyright notice

LumaViewPro is Copyright (c) 2023-2026 Etaluma, Inc. and is distributed under the MIT License; see `docs/LICENSE`.

---

## License text files

The license texts are in the installation: the families above in `docs/licenses/`, listed here, the Python runtime's in its own file, and every bundled package's in its own `dist-info` folder:

- `docs/licenses/LICENSE.MIT.txt`
- `docs/licenses/LICENSE.BSD-2-Clause.txt`
- `docs/licenses/LICENSE.BSD-3-Clause.txt`
- `docs/licenses/LICENSE.0BSD.txt`
- `docs/licenses/LICENSE.Apache-2.0.txt`
- `docs/licenses/LICENSE.matplotlib.txt`
- `docs/licenses/LICENSE.LGPL-2.1.txt`
- `docs/licenses/LICENSE.LGPL-3.0.txt`
- `docs/licenses/LICENSE.GPL-2.0.txt`
- `docs/licenses/LICENSE.GPL-3.0.txt` (which the LGPL-3.0 adds its permissions to)
- `docs/licenses/LICENSE.CC0-1.0.txt`
- `docs/licenses/LICENSE.Python.txt` -- the build interpreter's own license file, copied at each build: the PSF license, the Microsoft C runtime's terms, and the bzip2, libffi, OpenSSL, Tcl and Tk licenses its Windows build links.
- `docs/licenses/LICENSE.pyav-libraries.txt` -- the licenses and copyright notices of the libraries inside the PyAV wheel, but for the LGPL and GPL ones.
- `docs/licenses/LICENSE.swagger-ui-bundle.txt` -- the notices of the components compiled into Swagger UI's bundle, as its release ships them.
- Each bundled package's own license files are not copied here: the installation carries them where its wheel puts them, in the package's `<name>-<version>.dist-info` folder in the installation folder (the IDS license terms among them, and certifi's MPL-2.0 and Pillow's MIT-CMU), and imagecodecs' codec licenses in `imagecodecs\licenses\`.
- `docs/licenses/LICENSE.FLAC.txt`, `LICENSE.freetype.txt`, `LICENSE.harfbuzz.txt`, `LICENSE.jpeg.txt`, `LICENSE.modplug.txt`, `LICENSE.mpg123.txt`, `LICENSE.ogg-vorbis.txt`, `LICENSE.opus.txt`, `LICENSE.opusfile.txt`, `LICENSE.png.txt`, `LICENSE.tiff.txt`, `LICENSE.webp.txt`, `LICENSE.zlib.txt` — SDL2 sub-component licenses, pre-existing.
