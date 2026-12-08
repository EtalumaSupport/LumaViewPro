# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt application as macOS's background app: its launch takes nobody's focus, its windows stay behind theirs and draw.

A check that opens a window with a person working at the Mac runs this way
(``lumaviewpro_qt.py --background``, ``qt.testing``). An ordinary app comes to
the front when it launches; a background app (activation policy Prohibited)
never becomes active, so the person's typing stays where it was. Its windows
are on the screen behind theirs and draw at the display's rate.

Two facts this routine holds to, both measured on macOS 26 with PySide6
6.12: a window shown before the application has finished launching draws
once and is then taken off the screen, so the routine handles events until
the launch has finished; and a background app's window is never the active
window, so a check of what the active window's focus does (the input checks)
cannot run this way.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import time

from PySide6.QtGui import QGuiApplication

# NSApplicationActivationPolicyProhibited.
_PROHIBITED = 2
_LAUNCH_BOUND_S = 5.0


class _AppKit:
    """The Objective-C messages the routine and its read send, through the runtime's ``objc_msgSend``."""

    def __init__(self) -> None:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library('objc'))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        self._objc = objc
        self._application = self._send(ctypes.c_void_p)(
            objc.objc_getClass(b'NSApplication'), objc.sel_registerName(b'sharedApplication')
        )
        self._this_process = self._send(ctypes.c_void_p)(
            objc.objc_getClass(b'NSRunningApplication'),
            objc.sel_registerName(b'currentApplication'),
        )

    def _send(self, restype, *argtypes):
        prototype = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)
        return prototype(('objc_msgSend', self._objc))

    def set_activation_policy(self, policy: int) -> bool:
        return self._send(ctypes.c_bool, ctypes.c_long)(
            self._application, self._objc.sel_registerName(b'setActivationPolicy:'), policy
        )

    def activation_policy(self) -> int:
        return self._send(ctypes.c_long)(
            self._application, self._objc.sel_registerName(b'activationPolicy')
        )

    def finished_launching(self) -> bool:
        return self._send(ctypes.c_bool)(
            self._this_process, self._objc.sel_registerName(b'isFinishedLaunching')
        )


def make_background_app(app: QGuiApplication) -> None:
    """Make ``app`` a background app and finish its launch; before any window is shown.

    On the offscreen platform there is no window system and nothing to do.

    Raises:
        RuntimeError: the platform is neither macOS's nor offscreen, macOS
            refused the policy, or the launch did not finish within the bound.
    """
    platform = app.platformName()
    if platform == 'offscreen':
        return
    if platform != 'cocoa':
        raise RuntimeError(
            f"a background app is macOS's; this application's platform is {platform!r}"
        )
    appkit = _AppKit()
    if not appkit.set_activation_policy(_PROHIBITED):
        raise RuntimeError('macOS refused to make this application a background app')
    deadline = time.monotonic() + _LAUNCH_BOUND_S
    while not appkit.finished_launching():
        if time.monotonic() > deadline:
            raise RuntimeError(
                f'macOS did not finish launching this application within {_LAUNCH_BOUND_S:g} s; '
                'a window shown before the launch has finished draws once and stops'
            )
        app.processEvents()


def is_background_app(app: QGuiApplication) -> bool:
    """Whether ``app`` runs as a background app with its launch finished: on macOS only."""
    if app.platformName() != 'cocoa':
        return False
    appkit = _AppKit()
    return appkit.activation_policy() == _PROHIBITED and appkit.finished_launching()
