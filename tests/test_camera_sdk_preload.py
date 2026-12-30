"""Clean-state camera-SDK initialization guards.

The IDS image-processing DLL initializes reliably only in a near-empty
process: on-machine loader probes passed in every import order and
environment variant in bare processes, while every in-app import (after
pylon/Kivy/numpy/cv2 were resident) failed its DLL initialization routine.
The defense is structural ordering: the IDS stack is imported at the
earliest point of startup, before any heavy import, and always
ipl-package-first (its __init__ registers the DLL directory the other
pieces resolve against). These scans keep that ordering from silently
regressing; the app modules import Kivy/hardware SDKs, so source-level
assertions are the testable surface.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys
import types

import pytest

from _lumascope.modules import app_environment

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (_ROOT / rel).read_text(encoding='utf-8')


def test_preload_exists_and_stages_are_ipl_first():
    source = _read('src/_lumascope/modules/app_environment.py')
    tree = ast.parse(source)
    preload = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == 'preload_camera_sdks'
        ),
        None,
    )
    assert preload is not None, 'app_environment must own the camera-SDK preload'
    segment = ast.get_source_segment(source, preload)
    ipl = re.search(r'import ids_peak_ipl(?!\w)', segment)
    core = re.search(r'from ids_peak import ids_peak(?!\w)', segment)
    assert ipl is not None and core is not None, (
        'preload must import both the ipl package and the core binding'
    )
    assert ipl.start() < core.start(), 'preload must import ids_peak_ipl before the core binding'


@pytest.mark.parametrize('entry', ['lumaviewpro.py', 'lumaviewpro_qt.py'])
def test_startup_preloads_before_any_heavy_import(entry):
    source = _read(entry)
    call = source.find('\npreload_camera_sdks()')
    # A heavy library, or a module of the Qt window, which imports PySide6.
    # The window's package itself loads nothing: it says how PySide6 will.
    heavy = re.search(
        r'^\s*(?:import|from) (?:matplotlib|numpy|cv2|kivy|PySide6|qt\.\w+)\b', source, re.MULTILINE
    )
    assert call != -1, f'{entry} must invoke the camera-SDK preload'
    assert heavy is not None
    assert call < heavy.start(), (
        f'the camera-SDK preload must run before {heavy.group().strip()!r} (the first '
        'heavy import); a later preload meets an already-crowded process'
    )


def test_ids_driver_imports_ipl_package_first():
    source = _read('src/_lumascope/drivers/idscamera.py')
    bare_ipl = re.search(r'^import ids_peak_ipl$', source, re.MULTILINE)
    core = re.search(r'^from ids_peak import ids_peak$', source, re.MULTILINE)
    assert bare_ipl is not None and core is not None
    assert bare_ipl.start() < core.start(), (
        'idscamera must import ids_peak_ipl before the core binding -- the '
        'ipl package __init__ registers the DLL directory the core and the '
        'extension bridge resolve against'
    )


def test_a_second_preload_adds_nothing_to_the_banner(monkeypatch):
    # An installed Qt window preloads twice: in its runtime hook, before
    # PyInstaller's loads Qt, and in its launcher, which a source run needs.
    # a stand-in by design: the IDS wheels have no macOS or Linux build here,
    # and the subject is the report, not the binding.
    binding = types.ModuleType('ids_peak')
    binding.ids_peak = binding.ids_peak_ipl_extension = types.ModuleType('ids_peak.part')
    monkeypatch.setitem(sys.modules, 'ids_peak_ipl', types.ModuleType('ids_peak_ipl'))
    monkeypatch.setitem(sys.modules, 'ids_peak', binding)
    monkeypatch.setattr(app_environment, '_CAMERA_SDK_PRELOAD_REPORT', [])

    app_environment.preload_camera_sdks()
    app_environment.preload_camera_sdks()

    told = [line for line in app_environment.camera_sdk_probe() if line.startswith('ids preload')]
    assert told == ['ids preload: all stages imported in clean process state']
