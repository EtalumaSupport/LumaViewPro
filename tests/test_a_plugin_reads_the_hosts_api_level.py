"""What this LumaViewPro does that a plugin may rely on is its plugin API level.

No version could say it: ``version.txt``'s line is the promoted release name,
and hundreds of trunk commits share one beta number. The host carries one
integer, raised by any commit that changes behaviour a plugin relies on; a
plugin that needs a behaviour states the level as its module's
``PLUGIN_API_LEVEL_NEEDED``, and is not loaded below it
(tests/test_plugin_platform.py). The levels up to the freeze are one row of
plugin-api-levels.md, whose last level is the frozen API; every level after it
is a row of api-changelog.md, so a plugin author can find which level to ask
for.
"""

import re
from pathlib import Path

from _lumascope.modules.plugins import PLUGIN_API_LEVEL
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

_DOCS = Path(__file__).resolve().parents[1] / 'docs'


def test_the_session_answers_the_hosts_level():
    session = ScopeSession.create(complete_settings(), simulate=True)
    try:
        assert session.plugin_api_level == PLUGIN_API_LEVEL
    finally:
        session.shutdown()


def test_every_level_says_what_it_holds():
    frozen = re.findall(
        r'^\| levels 1 to (\d+) \|',
        (_DOCS / 'plugin-api-levels.md').read_text(),
        flags=re.MULTILINE,
    )
    assert len(frozen) == 1, (
        f'plugin-api-levels.md holds one row, "levels 1 to N", N the frozen API; found {frozen}'
    )
    after = re.findall(
        r'^\| (\d+) \|', (_DOCS / 'api-changelog.md').read_text(), flags=re.MULTILINE
    )
    assert [int(level) for level in after] == list(
        range(int(frozen[0]) + 1, PLUGIN_API_LEVEL + 1)
    ), (
        f"each level after the frozen {frozen[0]}, to the host's {PLUGIN_API_LEVEL}, "
        f'needs its row in api-changelog.md, in order; found {after}'
    )
