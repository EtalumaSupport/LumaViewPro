# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The 5.0 firmware's builds this LumaViewPro carries: where they are, and which is which.

Each build is a folder of compiled modules, the two-statement ``main.py``
that starts them, and a ``MANIFEST.json`` naming the board, the build and
every file with its size and hash; the Firmware repo's
``tools/build_firmware_mpy.py`` writes them. They sit in the build's
``data`` folder, beside the board INI files, because every build ships
that folder whole: the simulator boots a simulated board from one, and an
LED board in the field is updated to one, so both read them here.
"""

from typing import Final

from _lumascope.lib.build_files import build_root

BUILDS: Final = build_root() / 'data' / 'firmware' / 'el0940'

MOTOR_BUILD: Final = 'motor'
# The LED build for the boards in the field, on the MicroPython they carry.
FIELD_LED_BUILD: Final = 'led-field'
# The same modules for a new unit's MicroPython, the latest.
FACTORY_LED_BUILD: Final = 'led-factory'
# An LED build for each MicroPython an LED board runs.
LED_BUILDS: Final = (FIELD_LED_BUILD, FACTORY_LED_BUILD)
