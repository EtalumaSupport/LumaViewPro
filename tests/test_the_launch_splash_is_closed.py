# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The launch splash of an installed build is closed by the program, from either window's launcher.

PyInstaller's bootloader shows the splash, always on top, before Python runs,
and leaves it up until the program closes it through ``pyi_splash``, a module
only a frozen build has. ``close_launch_splash`` is the one routine that does.
"""

import sys
import types

from _lumascope.modules.app_environment import close_launch_splash


def test_a_frozen_build_closes_its_splash(monkeypatch):
    # A stand-in by design: only the bootloader of a built program provides pyi_splash.
    closed = []
    monkeypatch.setitem(
        sys.modules, 'pyi_splash', types.SimpleNamespace(close=lambda: closed.append(True))
    )
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    close_launch_splash()
    assert closed == [True]


def test_a_source_run_has_no_splash_to_close():
    """No ``pyi_splash`` exists there, so asking for it would stop the launch."""
    assert 'pyi_splash' not in sys.modules
    close_launch_splash()
    assert 'pyi_splash' not in sys.modules
