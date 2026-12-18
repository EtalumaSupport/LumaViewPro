# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A ``SimulatedScope`` refuses, as it is built, a field given a value of another type.

The record is the one judge of what a simulated session is built as, for
every host that builds one (a test, a script, the GUI's launch flags).
Before it judged its fields' types, a string where a bool goes was taken
as true (``camera_present='no'`` brought the camera up), and a bare model
name where a ``SimulatedModelAnswer`` goes crashed ``create`` with an
``AttributeError``. Each field is refused in the words a member's argument
of another type is: ``ArgumentTypeRefusedError`` ``'wrong_argument_type'``.
"""

from __future__ import annotations

from _lumascope.drivers.simulated_camera import SimulatedStall
from _lumascope.modules.exceptions import ArgumentTypeRefusedError, Refusal
from _lumascope.modules.lumascope_api.simulation import SimulatedModelAnswer, SimulatedScope


def test_each_field_of_another_type_is_refused_naming_the_field():
    given = {
        'model_answer': 'LS850T',
        'camera_present': 'no',
        'drift': 'no',
        'camera_supports_high_conversion_gain': 'no',
        'camera_stall': (0.0, 1.0),
        'file_stall': (0.0, 1.0),
        'focal_spread_um': '25',
        'unidentified_usb_devices': 1.5,
        'refused_stream_starts': '2',
        'unit_config': ['not', 'a', 'mapping'],
    }
    wrong = []
    for field, value in given.items():
        try:
            SimulatedScope(**{field: value})
        except Refusal as refused:
            # Any refusal is caught, so one in other words names its field
            # with the rest rather than ending the walk.
            told = (type(refused), refused.reason, getattr(refused, 'member', None))
            if told != (ArgumentTypeRefusedError, 'wrong_argument_type', 'SimulatedScope') or (
                refused.argument != field
            ):
                wrong.append(f'{field}={value!r}: {type(refused).__name__} {refused.reason!r}')
        else:
            wrong.append(f'{field}={value!r}: was built')
    assert not wrong, '\n'.join(wrong)


def test_each_field_of_its_own_type_is_built():
    simulated = SimulatedScope(
        model_answer=SimulatedModelAnswer('LS850T'),
        camera_present=False,
        camera_stall=SimulatedStall(0.0, 1.0),
        file_stall=SimulatedStall(0.5, 1.0),
        focal_spread_um=0,
        unidentified_usb_devices=2,
    )
    assert simulated.model_answer == SimulatedModelAnswer('LS850T')
    assert simulated.camera_present is False
    # An int where a float goes is a number, as at a member's door; kept as given.
    assert simulated.focal_spread_um == 0
