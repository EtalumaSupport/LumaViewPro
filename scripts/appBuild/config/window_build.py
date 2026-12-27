# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which window an installer carries, with or without the engineering plugin.

One spec builds both installers. ``build.ps1 -Engineering`` writes
``WINDOW_BUILD_FILE`` into the clone before PyInstaller runs, naming the
launcher the app starts from and the folder the plugin's wheel was unpacked
in; with no file (the customer build, a spec run by hand) the app is the
Kivy window and carries no plugin.

Before PyInstaller runs, ``build.ps1`` asks this module, run as a script,
whether the branch's LumaViewPro takes the plugin. The spec runs the gates on what PyInstaller collected, for faults a
build finishes without a word about and only an installed copy shows.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass

WINDOW_BUILD_FILE = 'window_build.json'

KIVY_ENTRY = 'lumaviewpro.py'
QT_ENTRY = 'lumaviewpro_qt.py'

# Run before any of PyInstaller's own runtime hooks; its file says why.
QT_RUNTIME_HOOK = 'rthook_qt_window'
_PYSIDE6_RUNTIME_HOOK = 'pyi_rth_pyside6'

# The packages whose own Python files ship as files, not in the archive, so
# a person can replace every part of them, as their LGPL-3.0 asks.
LOOSE_PACKAGES = ('PySide6', 'shiboken6')


@dataclass(frozen=True)
class WindowBuild:
    """The launcher the app starts from, and the plugin's folder or None."""

    entry: str
    plugin_folder: str | None

    @property
    def is_qt(self) -> bool:
        """Whether the app is the Qt window."""
        return self.entry == QT_ENTRY


def read_window_build(build_root: str) -> WindowBuild:
    """Return what ``build.ps1`` chose; the Kivy window with no plugin when it wrote no file.

    Raises:
        SystemExit: the file is not the build's handoff, or names a build
            there is none of: a launcher that is neither window's, a plugin
            folder that is not there, a plugin in the Kivy window.
    """
    path = os.path.join(build_root, WINDOW_BUILD_FILE)
    if not os.path.exists(path):
        return WindowBuild(KIVY_ENTRY, None)
    with open(path, encoding='utf-8') as file:
        handoff = json.load(file)
    try:
        entry = handoff['entry']
        plugin_folder = handoff['plugin_folder']
    except KeyError as missing:
        raise SystemExit(
            f'FATAL: {path} names no {missing}: build.ps1 writes entry and plugin_folder.'
        ) from None
    if entry not in (KIVY_ENTRY, QT_ENTRY):
        raise SystemExit(
            f'FATAL: {path} names the launcher {entry!r}; there are {KIVY_ENTRY} and {QT_ENTRY}.'
        )
    if plugin_folder is not None:
        if entry != QT_ENTRY:
            raise SystemExit(
                f'FATAL: {path} puts a plugin in {entry}; only the Qt window draws its panel.'
            )
        if not os.path.isdir(plugin_folder):
            raise SystemExit(f"FATAL: {path}: the plugin's folder {plugin_folder} is not a folder.")
    return WindowBuild(entry, plugin_folder)


def _of_package(names: Collection[str], *packages: str) -> list[str]:
    """The module names that are one of ``packages`` or inside one."""
    return sorted(name for name in names if name.split('.')[0] in packages)


def check_qt_analysis(archived: Collection[str], run_order: Sequence[str]) -> None:
    """Refuse a Qt build that reaches Kivy, or loads Qt before the window's own hook.

    Args:
        archived: The modules the Analysis put in the archive.
        run_order: The scripts the frozen app runs, first to last.

    Raises:
        SystemExit: Naming what is wrong.
    """
    kivy = _of_package(archived, 'kivy', 'kivy_deps')
    if kivy:
        raise SystemExit(
            f'FATAL: window gate: the Qt window reaches Kivy: {len(kivy)} module(s) in the '
            f'archive, first {kivy[0]}. Something the Qt launcher imports imports it.'
        )
    # No log of the installed app can show this one: the launcher sets the
    # same switch again, after PySide6 has already read it.
    order = [name for name in run_order if name in (QT_RUNTIME_HOOK, _PYSIDE6_RUNTIME_HOOK)]
    if order != [QT_RUNTIME_HOOK, _PYSIDE6_RUNTIME_HOOK]:
        raise SystemExit(
            f'FATAL: window gate: {QT_RUNTIME_HOOK} must run before {_PYSIDE6_RUNTIME_HOOK}, '
            f'which loads Qt; the frozen app runs {list(run_order)}.'
        )


def check_pyside_is_loose(dist_root: str, archived: Collection[str]) -> None:
    """Refuse a Qt build whose PySide6 or Shiboken6 Python files a person cannot replace.

    Raises:
        SystemExit: Naming the module in the archive, or the file not shipped.
    """
    in_archive = _of_package(archived, *LOOSE_PACKAGES)
    if in_archive:
        raise SystemExit(
            f'FATAL: licence gate: {in_archive[0]} is in the frozen archive, where a person '
            f"cannot replace it; {' and '.join(LOOSE_PACKAGES)}'s Python ships as files."
        )
    for package in LOOSE_PACKAGES:
        init = os.path.join(package, '__init__.py')
        if not os.path.isfile(os.path.join(dist_root, init)):
            raise SystemExit(f'FATAL: licence gate: {init} is missing from the dist tree.')


def check_plugin(dist_root: str, archived: Collection[str], *, engineering: bool) -> None:
    """Refuse an engineering build without the plugin, and any other build with one.

    The plugin is two things and the app needs both: its code, in the
    archive, and its registration, the entry point in its dist-info folder
    that LumaViewPro discovers it by.

    Raises:
        SystemExit: Naming what is missing, or what should not be there.
    """
    from _lumascope.modules.plugins import ENGINEERING_PLUGIN, ENTRY_POINT_GROUP

    code = _of_package(archived, ENGINEERING_PLUGIN)
    registered = sorted(
        point.name
        for dist in importlib.metadata.distributions(path=[dist_root])
        for point in dist.entry_points
        if point.group == ENTRY_POINT_GROUP
    )
    if not engineering:
        if code or registered:
            raise SystemExit(
                'FATAL: plugin gate: a customer build carries no plugin, and this one holds '
                f'{", ".join(sorted({*code, *registered}))}.'
            )
        return
    if ENGINEERING_PLUGIN not in code:
        raise SystemExit(f'FATAL: plugin gate: {ENGINEERING_PLUGIN} is not in the frozen archive.')
    if registered != [ENGINEERING_PLUGIN]:
        raise SystemExit(
            f'FATAL: plugin gate: the dist tree registers {registered} under '
            f'{ENTRY_POINT_GROUP}, not {ENGINEERING_PLUGIN} alone; LumaViewPro would not find it.'
        )


def plugin_version_taken(source_root: str, plugin_folder: str) -> str:
    """Return the plugin's version when the clone's LumaViewPro takes it.

    The plugin and the branch come from two repositories at two refs, so a
    pair that does not work together is possible; LumaViewPro's own check
    at start is asked here, where the answer costs a build and not a visit.

    Raises:
        SystemExit: in the words LumaViewPro would give at start.
    """
    # The plugin first: a copy the interpreter has installed is not the one
    # this build carries.
    sys.path[:0] = [plugin_folder, os.path.join(source_root, 'src')]
    from _lumascope.modules.path_utils import read_version
    from _lumascope.modules.plugins import ENGINEERING_PLUGIN, why_not_taken

    module = importlib.import_module(ENGINEERING_PLUGIN)
    host_version, _built = read_version()
    refused = why_not_taken(module, ENGINEERING_PLUGIN, host_version)
    if refused is not None:
        raise SystemExit(
            f'FATAL: LumaViewPro {host_version} does not take {ENGINEERING_PLUGIN}: {refused}.'
        )
    return module.spec.version


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != 'check-plugin':
        raise SystemExit("usage: window_build.py check-plugin <the plugin's folder>")
    _here = os.path.dirname(os.path.abspath(__file__))
    print(plugin_version_taken(os.path.join(_here, '..', '..', '..'), sys.argv[2]))
