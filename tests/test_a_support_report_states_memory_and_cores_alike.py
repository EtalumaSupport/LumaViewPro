# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A support report states total memory and the core count alike on every platform.

One name and one unit each, so a bundle is read without asking which
platform made it.
"""

import subprocess

import psutil

from _lumascope.modules import tech_support_report


def test_memory_and_cores_have_one_name_and_unit_on_every_platform(monkeypatch):
    # a stand-in by design: this host is one platform, so the others' commands cannot run.
    monkeypatch.setattr(
        subprocess,
        'run',
        lambda args, **kwargs: subprocess.CompletedProcess(args, 0, stdout='', stderr=''),
    )

    stated = {}
    for system in ('Windows', 'Darwin', 'Linux'):
        monkeypatch.setattr(tech_support_report.platform, 'system', lambda system=system: system)
        info = tech_support_report._collect_system_info()
        stated[system] = {
            key: value for key, value in info.items() if key.startswith(('ram_total', 'cpu_cores'))
        }

    expected = {
        'ram_total_gb': round(psutil.virtual_memory().total / 1024**3, 1),
        'cpu_cores': psutil.cpu_count(),
    }
    assert stated == dict.fromkeys(('Windows', 'Darwin', 'Linux'), expected)
