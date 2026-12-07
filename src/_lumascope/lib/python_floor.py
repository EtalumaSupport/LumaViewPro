# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The oldest Python the package runs on, and the refusal of an older one.

The package's import checks the running Python against the floor before
anything else of it loads (``_lumascope/__init__.py``). Without that, an
older Python dies at the first module that needs a newer one,
``lumascope_error``'s ``from enum import StrEnum``, with an ImportError
that names no version. So this module imports nothing of the package, and
its error is a plain exception, not a ``LumascopeError``: the root lives in
the module that cannot load here. The refusal is raised on any Python from
3.8, the oldest that parses the package's ``__init__``.
"""

PYTHON_FLOOR = (3, 12)


class PythonBelowFloorError(Exception):
    """The running Python is older than ``PYTHON_FLOOR``.

    Raised at the package's import, before anything else of it loads, on
    every host: the GUI shows it in its startup window, and the REST server
    and any other program show its words as the uncaught exception's
    message.

    Attributes:
        title: The heading a window shows above the words.
        running: The running Python's version, ``major.minor.micro``.
    """

    title = 'Unsupported Python Version'

    def __init__(self, version_info):
        self.running = '.'.join(str(part) for part in version_info[:3])
        floor = '.'.join(str(part) for part in PYTHON_FLOOR)
        super().__init__(
            f'LumaViewPro requires Python {floor} or later.\n'
            f'You are running Python {self.running}.\n\n'
            'Supported versions: 3.12, 3.13'
        )
