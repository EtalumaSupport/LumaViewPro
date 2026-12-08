# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The API's code, one private package; what in it is API is decided by its marks.

Its import is the one point every host passes first, so a Python older than
the floor is refused here before anything else of the package loads
(``lib/python_floor.py``), and a source run whose installed packages are not
the ones ``requirements.txt`` pins is refused before anything third-party
loads (``lib/installed_packages.py``).
"""

import sys

from _lumascope.lib.python_floor import PYTHON_FLOOR, PythonBelowFloorError

if sys.version_info < PYTHON_FLOOR:
    raise PythonBelowFloorError(sys.version_info)

# After the floor: the judge loads ``lumascope_error``, which an older Python cannot.
from _lumascope.lib.build_files import frozen
from _lumascope.lib.installed_packages import (
    PackagesNotAsPinnedError,
    packages_unlike_the_pins,
    running_python,
)

if not frozen() and (_rows := packages_unlike_the_pins()):
    raise PackagesNotAsPinnedError.not_as_pinned(_rows, running_python())
