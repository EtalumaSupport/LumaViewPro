# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A setter answers its read after the write, in Python as on the wire.

Over REST a setter is ``PUT`` on its read's URL and answers the read after
the write. These eight answered None in Python, so an in-process caller had
to read again for what a wire client was told; each now returns what its
read answers once the write is in. The guard over every setter's declared
answer is ``tests/guards/test_every_setter_answers_its_read.py``.
"""

from __future__ import annotations

from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.lumascope_api.camera import CameraAutoMode
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import TEST_TURRET_OBJECTIVES
from tests.settings_fixtures import complete_settings


def test_each_setter_answers_what_its_read_answers_after_the_write(tmp_path):
    # An LS850T for the turret, with a camera that has the conversion gain
    # mode, so each write below changes what its read answers.
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path),
            microscope='LS850T',
            turret_objectives=dict(TEST_TURRET_OBJECTIVES),
        ),
        simulate=True,
        simulated_scope=SimulatedScope(camera_supports_high_conversion_gain=True),
    )
    try:
        camera = session.scope.camera
        writes = {
            'set_engineering_mode': (
                lambda: session.set_engineering_mode(True),
                lambda: session.engineering_mode,
            ),
            'set_setting': (
                lambda: session.set_setting('video.max_fps', 30),
                lambda: session.setting('video.max_fps'),
            ),
            'assign_turret_objective': (
                lambda: session.assign_turret_objective(4, '4x Oly'),
                lambda: session.turret_objective(4),
            ),
            'set_scale_bar_enabled': (
                lambda: session.set_scale_bar_enabled(True),
                lambda: session.scale_bar_enabled,
            ),
            'set_auto_exposure': (
                lambda: camera.set_auto_exposure(CameraAutoMode.CONTINUOUS),
                lambda: camera.auto_exposure,
            ),
            'set_high_conversion_gain': (
                lambda: camera.set_high_conversion_gain(True),
                lambda: camera.high_conversion_gain,
            ),
            # The simulated camera has no line-noise filter: off is its
            # state, which the write records.
            'set_line_noise_reduction': (
                lambda: camera.set_line_noise_reduction(False),
                lambda: camera.line_noise_reduction,
            ),
            'set_image_mode': (
                lambda: camera.set_image_mode(ImageMode.SCIENTIFIC),
                lambda: camera.image_mode,
            ),
        }
        answered = {name: (write(), read()) for name, (write, read) in writes.items()}
        differ = {
            name: pair for name, pair in answered.items() if pair[0] is None or pair[0] != pair[1]
        }
        assert differ == {}, 'each setter answers its read: (answer, read)'
        assert answered['assign_turret_objective'][0] == '4x Oly'
        assert answered['set_setting'][0] == 30
    finally:
        session.shutdown()
