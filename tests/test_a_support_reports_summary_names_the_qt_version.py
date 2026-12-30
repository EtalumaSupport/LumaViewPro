# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A support report's summary names the version of the toolkit the window is drawn with.

The summary lists the few packages a bundle's reader asks for first. A window
fault is read against the version of Qt for Python, so it is one of them.
"""

import subprocess
from importlib.metadata import version

from _lumascope.modules import tech_support_report


def test_the_summary_names_the_qt_version(monkeypatch):
    # a stand-in by design: the host's commands answer nothing here, being no part of the subject.
    monkeypatch.setattr(
        subprocess,
        'run',
        lambda args, **kwargs: subprocess.CompletedProcess(args, 0, stdout='', stderr=''),
    )

    packages = tech_support_report._collect_system_info()['critical_packages']

    named = [line for line in packages if line.lower().startswith('pyside6')]
    assert [line.partition('==')[2] for line in named] == [version('PySide6-Essentials')], packages
