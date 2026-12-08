# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every closed set the API publishes spells its values in lower snake case.

A value is the word a wire client sends and reads (``"continuous"``,
``"max"``); the values freeze with the API, so a client that has learnt one
set's spelling can guess the next. Four sets once spelled theirs otherwise
(``'Continuous'``, ``'Max'``, ``'Linear'``, ``'CONVERGED'``), and a client
that guessed from the other sets was refused. A word a window shows is a
member's ``label``, never its value.

The exemptions each name their reason. The published sets are the enums
the public face exports, as the member-case guard walks them.
"""

import re

from tests.guards.test_a_published_closed_sets_members_are_upper_case import (
    _published_closed_sets,
)

_LOWER_SNAKE_CASE = re.compile(r'[a-z0-9]+(_[a-z0-9]+)*')

_EXEMPT = {
    # Format names a person reads and picks, stored as such in settings.
    'OutputFormat': 'format names a person reads',
    # Axis letters, as a person and the motor boards name them; the
    # Micro-Manager adapter sends 'ALL'.
    'Axis': 'axis letters',
    'StageAxis': 'axis letters',
    'PlateAxis': 'axis letters',
    'HomeTarget': "axis letters and 'ALL'",
    # The camera's own GenICam chunk names.
    'FrameChunk': "the camera's GenICam names",
    # Dotted mount names, provisional until the freeze.
    'UIMountPoint': 'dotted mount names',
}


def test_every_published_closed_sets_values_are_lower_snake_case():
    sets = dict(_published_closed_sets())
    assert sets, 'the public face exports no enum; the walk found nothing to judge'
    gone = sorted(set(_EXEMPT) - set(sets))
    assert not gone, f'an exemption names a set the public face no longer exports: {gone}'
    offenders = {
        name: [m.value for m in cls if not _LOWER_SNAKE_CASE.fullmatch(str(m.value))]
        for name, cls in sets.items()
        if name not in _EXEMPT
    }
    offenders = {name: values for name, values in offenders.items() if values}
    assert not offenders, (
        'a published closed set spells a value other than lower snake case '
        f'(the word a window shows is a label beside the value): {offenders}'
    )
