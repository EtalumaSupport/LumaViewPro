# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""No sentence the API says names a control only the window has.

An outcome's words say what to do, and they reach a REST client, a script
and an agent as well as the person at the window. Fourteen once named the
window's controls where an API member does the same: "press Save Focus",
"Recording max FPS in Advanced Settings", "Open the drawer", "restart LVP".
A caller with no window found no member by those names. Each now says the
action, true on every host; where a member answers it, the member is in
its reason's meaning.

Read: every sentence a person may read in ``src`` (``ast_seams``'s census,
the log guard's), since every outcome is built there; the GUI's
own code is not, where its controls are the words. Judged by the whole word, so
``STOP``, the board's command, and ``LumaViewPro`` pass.
"""

import re

from tests import ast_seams

_WINDOW_CONTROL = re.compile(
    r'\b(press|presses|pressed|pressing|drawers?|advanced settings|lvp|the app)\b',
    re.IGNORECASE,
)


def test_no_sentence_the_api_says_names_a_window_control():
    naming = [
        f'{rel}:{line} ({named.group(0)!r}: {text[:80]!r})'
        for rel, tree in ast_seams.iter_package_modules(('src',))
        for line, _cls, text in ast_seams.sentences_a_person_reads(tree)
        if (named := _WINDOW_CONTROL.search(text))
    ]

    assert not naming, (
        "these sentences name the window's controls, which a REST client or a "
        'script does not have: say the action, true on every host, and put the '
        "member in the reason's meaning:\n  " + '\n  '.join(naming)
    )
