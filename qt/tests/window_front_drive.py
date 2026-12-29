# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""On Windows the window opens in front of a program the person clicked while LumaViewPro was starting.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.window_front_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator. Before
the host opens its window, another program's window takes the screen, as a
click on it does. Once the start has finished it reads whether the window
stands above that one, and whether it is kept above every other from then
on, closes, and prints on one line after the mark what it read.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'WINDOW_FRONT_REPORT '

_GW_HWNDNEXT = 2
_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x8

# Another program's window: over the whole screen and in front, its handle
# printed once it is.
_OTHER_PROGRAM = """
import tkinter
window = tkinter.Tk()
window.state('zoomed')
window.attributes('-topmost', True)
window.update()
window.attributes('-topmost', False)
window.focus_force()
window.update()
print(int(window.wm_frame(), 16), flush=True)
window.mainloop()
"""

_report: dict = {}


def _user32():
    user32 = ctypes.WinDLL('user32')
    user32.GetTopWindow.restype = user32.GetWindow.restype = ctypes.c_void_p
    user32.GetTopWindow.argtypes = [ctypes.c_void_p]
    user32.GetWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
    return user32


def _front_to_back(user32) -> list[int]:
    """Every top-level window's handle, the front one first."""
    handles = []
    handle = user32.GetTopWindow(None)
    while handle:
        handles.append(handle)
        handle = user32.GetWindow(handle, _GW_HWNDNEXT)
    return handles


def _drive(host, arguments) -> None:
    from qt.tests.host_drive import Steps

    user32 = _user32()
    other = subprocess.Popen(
        [sys.executable, '-c', _OTHER_PROGRAM], stdout=subprocess.PIPE, text=True
    )
    other_window = int(other.stdout.readline())

    def when_started(session) -> None:
        try:
            ours = int(host.window.winId())
            order = _front_to_back(user32)
            _report['above_the_other_program'] = order.index(ours) < order.index(other_window)
            style = user32.GetWindowLongW(ours, _GWL_EXSTYLE)
            _report['kept_above_every_program'] = bool(style & _WS_EX_TOPMOST)
        finally:
            other.kill()
        host.request_close(confirmed=True)

    host.run_when_started(Steps(host, _report).closing_on_raise(when_started))


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0', '--no-engineering'], background=False)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
