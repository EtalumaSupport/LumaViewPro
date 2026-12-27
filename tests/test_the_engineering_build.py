# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which window an installer carries, and what the build refuses to ship with it.

``build.ps1`` writes its choice into ``window_build.json`` and the release
spec reads it through ``window_build.read_window_build``: the Kivy window
with no plugin when there is none (the customer build and a spec run by
hand), or the Qt window, with the engineering plugin in its own folder. The
spec then runs the module's gates on what PyInstaller collected. PyInstaller
does not run here, and a good build meets only a gate's passing side, so each
refusal is run on names and trees laid out as a build lays them.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

CONFIG = pathlib.Path(__file__).resolve().parent.parent / 'scripts' / 'appBuild' / 'config'


def _load_window_build():
    # The spec imports it from its folder by path; the test does the same.
    spec = importlib.util.spec_from_file_location('window_build', CONFIG / 'window_build.py')
    module = importlib.util.module_from_spec(spec)
    # A dataclass reads its own module's names from here as it is made.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


window_build = _load_window_build()

HOOKS_IN_ORDER = ['rthook_qt_window', 'pyi_rth_inspect', 'pyi_rth_pyside6', 'lumaviewpro_qt']


def _choose(root: pathlib.Path, **choice) -> None:
    (root / window_build.WINDOW_BUILD_FILE).write_text(json.dumps(choice), encoding='utf-8')


def _dist_with_plugin_registered(root: pathlib.Path, group: str = 'lvp.plugins') -> pathlib.Path:
    dist_info = root / 'etaluma_engineering-1.0.271.dist-info'
    dist_info.mkdir(parents=True)
    (dist_info / 'METADATA').write_text(
        'Metadata-Version: 2.1\nName: etaluma-engineering\nVersion: 1.0.271\n'
    )
    (dist_info / 'entry_points.txt').write_text(
        f'[{group}]\netaluma_engineering = etaluma_engineering\n'
    )
    return root


def _dist_with_pyside_loose(root: pathlib.Path) -> pathlib.Path:
    for package in ('PySide6', 'shiboken6'):
        (root / package).mkdir(parents=True)
        (root / package / '__init__.py').write_text('')
    return root


def test_a_build_that_chose_nothing_is_the_kivy_window_with_no_plugin(tmp_path):
    build = window_build.read_window_build(str(tmp_path))

    assert (build.entry, build.is_qt, build.plugin_folder) == ('lumaviewpro.py', False, None)


def test_the_engineering_choice_is_the_qt_window_with_the_plugins_folder(tmp_path):
    plugin = tmp_path / 'plugin'
    plugin.mkdir()
    _choose(tmp_path, entry='lumaviewpro_qt.py', plugin_folder=str(plugin))

    build = window_build.read_window_build(str(tmp_path))

    assert (build.entry, build.is_qt, build.plugin_folder) == (
        'lumaviewpro_qt.py',
        True,
        str(plugin),
    )


def test_a_choice_the_spec_cannot_build_is_refused(tmp_path):
    plugin = tmp_path / 'plugin'
    plugin.mkdir()

    _choose(tmp_path, entry='lumaviewpro_qt.py', plugin_folder=str(tmp_path / 'gone'))
    with pytest.raises(SystemExit, match='gone is not a folder'):
        window_build.read_window_build(str(tmp_path))

    # The Kivy window draws no plugin's panel.
    _choose(tmp_path, entry='lumaviewpro.py', plugin_folder=str(plugin))
    with pytest.raises(SystemExit, match='only the Qt window'):
        window_build.read_window_build(str(tmp_path))

    _choose(tmp_path, entry='other.py', plugin_folder=None)
    with pytest.raises(SystemExit, match=r"'other\.py'"):
        window_build.read_window_build(str(tmp_path))

    _choose(tmp_path, entry='lumaviewpro_qt.py')
    with pytest.raises(SystemExit, match="names no 'plugin_folder'"):
        window_build.read_window_build(str(tmp_path))


def test_a_qt_build_with_kivy_in_its_archive_is_refused():
    window_build.check_qt_analysis(['qt.host', 'kivyish'], HOOKS_IN_ORDER)

    with pytest.raises(SystemExit, match=r'kivy\.app'):
        window_build.check_qt_analysis(['qt.host', 'kivy.app'], HOOKS_IN_ORDER)


def test_a_qt_build_whose_window_hook_does_not_run_before_pyside6s_is_refused():
    late = ['pyi_rth_pyside6', 'rthook_qt_window', 'lumaviewpro_qt']
    with pytest.raises(SystemExit, match='before pyi_rth_pyside6'):
        window_build.check_qt_analysis(['qt.host'], late)

    # Either one gone: the order cannot be told, so it is not taken as good.
    for missing in ('rthook_qt_window', 'pyi_rth_pyside6'):
        with pytest.raises(SystemExit, match='before pyi_rth_pyside6'):
            window_build.check_qt_analysis(
                ['qt.host'], [name for name in HOOKS_IN_ORDER if name != missing]
            )


def test_pyside6_must_ship_as_files_a_person_can_replace(tmp_path):
    dist = _dist_with_pyside_loose(tmp_path)
    window_build.check_pyside_is_loose(str(dist), ['qt.host'])

    # The archive's copy would be the one read, whatever the loose file says.
    with pytest.raises(SystemExit, match=r'shiboken6\.Shiboken'):
        window_build.check_pyside_is_loose(str(dist), ['qt.host', 'shiboken6.Shiboken'])

    (dist / 'PySide6' / '__init__.py').unlink()
    with pytest.raises(SystemExit, match='PySide6'):
        window_build.check_pyside_is_loose(str(dist), ['qt.host'])


def test_an_engineering_build_carries_the_plugin_and_its_registration(tmp_path):
    archived = ['qt.host', 'etaluma_engineering', 'etaluma_engineering.panel']
    dist = _dist_with_plugin_registered(tmp_path / 'dist')
    window_build.check_plugin(str(dist), archived, engineering=True)

    with pytest.raises(SystemExit, match='archive'):
        window_build.check_plugin(str(dist), ['qt.host'], engineering=True)

    # Its dist-info there, but not under the group LumaViewPro discovers.
    unregistered = _dist_with_plugin_registered(tmp_path / 'unregistered', group='other.group')
    with pytest.raises(SystemExit, match=r'lvp\.plugins'):
        window_build.check_plugin(str(unregistered), archived, engineering=True)


def test_a_customer_build_with_a_plugin_in_it_is_refused(tmp_path):
    clean = tmp_path / 'clean'
    clean.mkdir()
    window_build.check_plugin(str(clean), ['ui.app'], engineering=False)

    with pytest.raises(SystemExit, match='etaluma_engineering'):
        window_build.check_plugin(
            str(clean), ['ui.app', 'etaluma_engineering.panel'], engineering=False
        )

    registered = _dist_with_plugin_registered(tmp_path / 'registered')
    with pytest.raises(SystemExit, match='etaluma_engineering'):
        window_build.check_plugin(str(registered), ['ui.app'], engineering=False)


def _plugin_folder(root: pathlib.Path, needs: str) -> pathlib.Path:
    """The plugin as its wheel unpacks, its module stating what LumaViewPro it needs."""
    package = root / 'etaluma_engineering'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text(
        'from lumascope import PluginSpec\n'
        "spec = PluginSpec(name='etaluma_engineering', version='99.0.0', "
        "requires_lvp_version='>=4.0.0', description='a plugin')\n"
        f'{needs}\n'
        'def register(ctx):\n    raise AssertionError("the build registers nothing")\n'
    )
    return root


def _ask_the_build(plugin_folder: pathlib.Path) -> subprocess.CompletedProcess:
    # As build.ps1 runs it: a process of its own, which imports the plugin.
    return subprocess.run(
        [sys.executable, str(CONFIG / 'window_build.py'), 'check-plugin', str(plugin_folder)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_the_build_asks_lumaviewpro_whether_it_takes_the_plugin(tmp_path):
    taken = _ask_the_build(_plugin_folder(tmp_path / 'taken', 'PLUGIN_API_LEVEL_NEEDED = 1'))
    assert (taken.returncode, taken.stdout.strip()) == (0, '99.0.0'), taken.stderr

    # The refusal a person would read at start, on the build PC instead.
    refused = _ask_the_build(
        _plugin_folder(tmp_path / 'refused', 'PLUGIN_API_LEVEL_NEEDED = 1_000_000')
    )
    assert refused.returncode != 0
    assert '1000000' in refused.stderr and 'plugin API level' in refused.stderr
    assert refused.stdout.strip() == ''
