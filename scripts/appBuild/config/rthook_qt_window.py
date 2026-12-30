# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt launcher's first two steps, run before PyInstaller's PySide6 hook loads Qt.

In a frozen build PyInstaller's own hook imports PySide6 before the launcher
runs, which is too late for both: ``qt`` sets how PySide6 loads, read once at
its first import, and the IDS camera stack must initialize before Qt's
libraries are in the process. A custom runtime hook runs ahead of
PyInstaller's, so a frozen start loads in a source run's order.
"""

import qt  # noqa: F401
from _lumascope.modules.app_environment import preload_camera_sdks

preload_camera_sdks()
