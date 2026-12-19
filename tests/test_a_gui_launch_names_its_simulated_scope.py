# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A GUI launch's ``--sim-*`` flags name the simulated scope, read by one routine.

``sim_launch.take_simulated_scope`` is every GUI host's one parse of the
ten flags: it takes each out of ``argv`` and answers the ``SimulatedScope``
they name, None for a real scope. A value a flag cannot take, a flag
without ``--simulate``, and a value the record refuses are each one
``SimLaunchFlagError``, reason ``sim_launch_flag_refused``, whose words name
the flag and its spellings, which a host shows as its launch's refusal.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from _lumascope.drivers.simulated_camera import SimulatedStall
from _lumascope.drivers.simulated_specimen import Slide
from _lumascope.modules.lumascope_api.simulation import (
    SimulatedCameraReadRefusal,
    SimulatedCameraWriteRefusal,
    SimulatedScope,
)
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.sim_launch import SimLaunchFlagError, take_simulated_scope


def _scope(*flags: str) -> SimulatedScope:
    argv = ['lumaviewpro.py', *flags, '--walk=w.json']
    scope = take_simulated_scope(argv, simulate=True)
    assert argv == ['lumaviewpro.py', '--walk=w.json']
    return scope


def test_each_flag_sets_the_fields_its_spellings_name(tmp_path):
    pictures = tmp_path / 'pictures'
    pictures.mkdir()
    assert cv2.imwrite(str(pictures / 'BF.jpg'), np.full((120, 160), 90, dtype=np.uint8))
    unit = tmp_path / 'motorconfig.json'
    unit.write_text(json.dumps({'name': 'an OEM unit'}), encoding='utf-8')
    # Each launch, and the fields of the record it names that differ from
    # the record's defaults.
    cases = [
        ((), {'drift': True}),
        (('--sim-camera-stall=30,20',), {'camera_stall': SimulatedStall(after_s=30.0, for_s=20.0)}),
        (('--sim-file-stall=5,2.5',), {'file_stall': SimulatedStall(after_s=5.0, for_s=2.5)}),
        (('--sim-focal-spread=25',), {'focal_spread_um': 25.0}),
        (
            ('--sim-refused-camera-write=gain,raise',),
            {'refused_camera_writes': (SimulatedCameraWriteRefusal('gain', 'raise', 1),)},
        ),
        (
            ('--sim-refused-camera-read=minimum_exposure,failed,3',),
            {
                'refused_camera_reads': (
                    SimulatedCameraReadRefusal('minimum_exposure', 'failed', 3),
                )
            },
        ),
        (('--sim-camera=absent',), {'camera_present': False}),
        (('--sim-camera=hcg',), {'camera_supports_high_conversion_gain': True}),
        (('--sim-slide=cells',), {'slide': Slide.CELLS}),
        (('--sim-slide=ronchi',), {'slide': Slide.RONCHI}),
        (('--sim-slide=ronchi:100',), {'slide': Slide.RONCHI, 'ronchi_lines_per_mm': 100.0}),
        (
            (f'--sim-slide=images:{pictures}',),
            {'slide': Slide.IMAGES, 'slide_images': str(pictures)},
        ),
        (('--sim-scene=still',), {'drift': False}),
        (('--sim-scene=drift',), {'drift': True}),
        (('--sim-unit-config=' + str(unit),), {'unit_config': {'name': 'an OEM unit'}}),
        (('--sim-no-firmware=led',), {'boards_without_firmware': frozenset({Board.LED})}),
        (('--sim-no-firmware=motor',), {'boards_without_firmware': frozenset({Board.MOTOR})}),
        (
            ('--sim-no-firmware=led,motor',),
            {'boards_without_firmware': frozenset({Board.LED, Board.MOTOR})},
        ),
    ]
    wrong = []
    for flags, changed in cases:
        expected = SimulatedScope(**{'drift': True, **changed})
        if _scope(*flags) != expected:
            wrong.append(f'{flags}: {_scope(*flags)} is not {expected}')
    assert not wrong, '\n'.join(wrong)


def test_a_launch_without_simulate_names_no_simulated_scope():
    argv = ['lumaviewpro.py']

    assert take_simulated_scope(argv, simulate=False) is None


def test_a_value_a_flag_cannot_take_is_refused_naming_the_flag_and_its_spellings(tmp_path):
    # Each launch, and the words its refusal starts with.
    cases = [
        (['--sim-camera-stall=30'], '--sim-camera-stall=AFTER,FOR (seconds): '),
        (['--sim-file-stall=a,b'], '--sim-file-stall=AFTER,FOR (seconds): '),
        (['--sim-focal-spread=far'], '--sim-focal-spread=UM: '),
        (
            ['--sim-refused-camera-write=gain,raise,1,2'],
            '--sim-refused-camera-write=NODE,ANSWER[,COUNT]: ',
        ),
        (
            ['--sim-refused-camera-read=nothing,failed'],
            '--sim-refused-camera-read=NODE,ANSWER[,COUNT]: ',
        ),
        (['--sim-camera=gone'], "--sim-camera=absent|hcg: 'gone' is not absent or hcg"),
        (['--sim-slide=glass'], '--sim-slide=cells|ronchi[:LINES_PER_MM]|images:<folder>: '),
        (['--sim-scene=shaking'], "--sim-scene=still|drift: 'shaking' is not still or drift"),
        ([f'--sim-unit-config={tmp_path / "missing.json"}'], '--sim-unit-config=<file>: '),
        (
            ['--sim-no-firmware=camera'],
            "--sim-no-firmware=led|motor|led,motor: 'camera' is not led or motor",
        ),
        (
            ['--sim-scene=still', '--sim-scene=drift'],
            '--sim-scene=still|drift: give --sim-scene once',
        ),
        # A pitch the flag reads but the record refuses.
        (['--sim-slide=ronchi:-4'], '--simulate: '),
    ]
    wrong = []
    for flags, words in cases:
        try:
            take_simulated_scope(['lumaviewpro.py', *flags], simulate=True)
        except SimLaunchFlagError as refusal:
            if refusal.reason != 'sim_launch_flag_refused' or not str(refusal).startswith(words):
                wrong.append(f'{flags}: {refusal.reason} {refusal}')
        else:
            wrong.append(f'{flags}: not refused')
    assert not wrong, '\n'.join(wrong)


def test_a_flag_without_simulate_is_refused_and_taken_out_of_argv():
    argv = ['lumaviewpro.py', '--sim-slide=ronchi']

    with pytest.raises(SimLaunchFlagError, match=r'^--sim-slide=.*: --sim-slide needs --simulate$'):
        take_simulated_scope(argv, simulate=False)
    assert argv == ['lumaviewpro.py']
