# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Windows release build carries the user manual, and the desktop shortcut opens it.

The release spec renders the manual from the clone (``manual_bundle``) and
ships the PDF under the install folder; ``Package.wxs`` puts a desktop
shortcut to it. A rename on one side alone leaves a shortcut to nothing and
every build still succeeds, so the two are held to one path here. A build
that cannot render the manual is refused before PyInstaller packs anything.
PyInstaller, WiX and Quarto's real render do not run here.
"""

from __future__ import annotations

import importlib.util
import ntpath
import os
import pathlib
import stat
from xml.etree import ElementTree

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / 'scripts' / 'appBuild' / 'config'
PACKAGE_WXS = REPO_ROOT / 'scripts' / 'appBuild' / 'build_exe' / 'wix' / 'Package.wxs'
WIX_NS = '{http://wixtoolset.org/schemas/v4/wxs}'
INSTALL_FOLDER = '[INSTALLFOLDER]'


def _load_manual_bundle():
    # The spec imports it from its folder by path; the test does the same.
    spec = importlib.util.spec_from_file_location('manual_bundle', CONFIG / 'manual_bundle.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


manual_bundle = _load_manual_bundle()


def test_the_desktop_shortcut_opens_the_pdf_where_the_build_installs_it():
    targets = [
        shortcut.get('Target')
        for shortcut in ElementTree.parse(PACKAGE_WXS).iter(f'{WIX_NS}Shortcut')
        if shortcut.get('Target', '').lower().endswith('.pdf')
    ]
    assert len(targets) == 1, f'expected one shortcut to a PDF in Package.wxs, found {targets}'
    target = targets[0]
    assert target.startswith(INSTALL_FOLDER), target
    installed = ntpath.normpath(target[len(INSTALL_FOLDER) :])
    assert installed == ntpath.normpath(manual_bundle.INSTALLED_PATH)


def test_a_build_host_without_quarto_is_refused_naming_the_install_steps(tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(SystemExit, match=r'Quarto is not on PATH.*docs/manual/README\.md'):
        manual_bundle.manual_bundle_entries(str(tmp_path))


@pytest.mark.skipif(os.name == 'nt', reason='the failing quarto is a POSIX script')
def test_a_render_that_fails_refuses_the_build(tmp_path, monkeypatch):
    # a stand-in by design: the subject is the refusal of a failed render, and
    # the suite's hosts have no Quarto; this one exits as a failed render does.
    quarto = tmp_path / 'quarto'
    quarto.write_text('#!/bin/sh\necho "ERROR: render failed" >&2\nexit 3\n')
    quarto.chmod(quarto.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(SystemExit, match=r'did not render \(quarto exit 3\)'):
        manual_bundle.manual_bundle_entries(str(tmp_path))
