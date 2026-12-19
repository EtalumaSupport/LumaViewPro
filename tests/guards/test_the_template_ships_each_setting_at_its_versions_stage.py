# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A setting shipped by stage holds its version's stage's value, and the reference states both stages.

``settings_paths.SHIPPED_BY_STAGE`` names the settings a new install gets at
one value until its version is released and at another once it is: the
log level is VERBOSE on a line not yet released (the patch line, the trunk),
whose logs carry the routine hardware traffic, and INFO on a release, whose
logs carry events and anomalies. A released version is a plain ``X.Y.Z``;
any suffix (``-beta1``, ``-dev``) is not released. The flip is made by hand
at the release, so the first test fails the build until the template agrees
with ``version.txt``; the second keeps the reference the same on every line,
whichever stage's value its template holds.
"""

import copy
import re

from _lumascope.modules.path_utils import read_version
from _lumascope.modules.settings_paths import SHIPPED_BY_STAGE, _leaf_paths
from tests import api_reference
from tests.settings_fixtures import shipped_template


def _released(version: str) -> bool:
    return re.fullmatch(r'\d+\.\d+\.\d+', version) is not None


def test_the_template_holds_each_staged_setting_at_the_versions_stage():
    version, _ = read_version()
    stage = 'on_release' if _released(version) else 'before_release'
    shipped = dict(_leaf_paths(shipped_template()))
    wrong = {
        path: (shipped[path], getattr(staged, stage))
        for path, staged in SHIPPED_BY_STAGE.items()
        if shipped[path] != getattr(staged, stage)
    }
    assert not wrong, (
        f'data/settings.json with version.txt {version!r} ships (held, owed) {wrong}: '
        'a line not yet released ships each before_release, a release each on_release'
    )


def _template_at(stage: str) -> dict:
    template = copy.deepcopy(shipped_template())
    for path, staged in SHIPPED_BY_STAGE.items():
        *blocks, key = path.split('.')
        block = template
        for name in blocks:
            block = block[name]
        block[key] = getattr(staged, stage)
    return template


def test_the_reference_is_the_same_whichever_stage_the_template_holds(monkeypatch):
    tables = {}
    for stage in ('before_release', 'on_release'):
        monkeypatch.setattr(
            api_reference, 'shipped_template', lambda stage=stage: _template_at(stage)
        )
        tables[stage] = api_reference._settings_table()
    assert tables['before_release'] == tables['on_release'], (
        "the reference's settings table reads a stage-shipped setting's value from the template; "
        'it states both stages (SHIPPED_BY_STAGE)'
    )
