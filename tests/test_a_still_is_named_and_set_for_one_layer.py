# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A still is named for the shown layer, and taken at that layer's stored settings.

The LEDs are written on the IO lane and the camera on the camera lane, so
the light could change without the camera following, and a still was named
for one layer and taken at another's: after a run (named for its last step
at the pre-run layer's settings), after a typed value, and pressed between a
show's LED and camera halves. The still has the camera hold the shown layer
inside its own camera-lane task (``manual_capture``,
``ImagingAPI.capture_holding_channel_on_lane``), unless a raw camera write came
last: then the raw values stand and the frame's record says no layer was
held. A still named for the lit LED left the camera holding that LED's
layer while another was shown, so another LED lit refuses the still,
as it refuses a recording's start.
"""

from __future__ import annotations

import logging

import pytest

from _lumascope.modules.exceptions import CaptureFailedError, HardwareCommandRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0, LED1

# Distinct from each other and from the simulated camera's default (10 ms, 1 dB).
_BF = {'exposure_ms': 2.0, 'gain_db': 1.0, 'auto_gain': False}
_BLUE = {'exposure_ms': 88.0, 'gain_db': 3.0, 'auto_gain': False}
_GREEN = {'exposure_ms': 55.0, 'gain_db': 4.0, 'auto_gain': False}


@pytest.fixture
def session(tmp_path):
    built = ScopeSession.create(
        complete_settings(
            BF=_BF,
            **{LED0: _BLUE, LED1: _GREEN},
            live_folder=str(tmp_path),
            separate_folder_per_channel=False,
        ),
        simulate=True,
    )
    home_sim_scope(built.scope)
    built.show_channel('BF')
    yield built
    try:
        built.shutdown()
    except Exception:
        logging.getLogger(__name__).debug('teardown noise is not the measurement', exc_info=True)


def _still(session):
    """The still's channel (from its file name) and its frame's record."""
    (still,) = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
        timeout=30
    )
    return still.file.name, still.record


def _settings_of(record) -> tuple[float, float]:
    return round(record.exposure_ms, 3), round(record.gain_db, 3)


def _stored(layer) -> tuple[float, float]:
    values = {'BF': _BF, LED0: _BLUE, LED1: _GREEN}[layer]
    return values['exposure_ms'], values['gain_db']


def _files(tmp_path) -> list:
    return sorted(p.name for p in tmp_path.rglob('*') if p.is_file())


def test_a_still_with_another_led_lit_is_refused_and_the_camera_keeps_the_shown_layer(
    session, tmp_path
):
    """BF shown, LED 0 lit raw: named for BF the frame would be lit by LED 0,
    and named for LED 0 it left the camera on LED 0's settings under BF."""
    session.scope.illumination.led_on(LED0, 100.0)

    with pytest.raises(HardwareCommandRefusedError) as refused:
        session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(timeout=30)

    assert refused.value.reason == 'other_led_lit'
    assert session.scope.camera.get_held_channel() == 'BF'
    assert _files(tmp_path) == []


def test_a_still_with_two_leds_lit_is_refused(session, tmp_path):
    session.show_channel(LED0)
    session.light_shown_channel(True)
    session.scope.illumination.led_on(LED1, 50.0)

    with pytest.raises(HardwareCommandRefusedError) as refused:
        session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(timeout=30)

    assert refused.value.reason == 'other_led_lit'
    assert session.scope.camera.get_held_channel() == LED0
    assert _files(tmp_path) == []


def test_after_a_still_the_camera_holds_the_shown_layer(session):
    """The camera off the shown layer (another layer's settings put on it)
    is put back on the shown layer by the still, and stays there."""
    session.show_channel(LED0)
    session.apply_channel_camera(LED1)
    assert session.scope.camera.get_held_channel() == LED1

    name, record = _still(session)

    assert f'_{LED0}_' in name
    assert _settings_of(record) == _stored(LED0)
    assert record.held_channel == LED0
    assert session.scope.camera.get_held_channel() == LED0


def test_a_still_after_a_run_is_one_layers(session, tmp_path):
    """BF shown before a one-step LED 0 scan: the still after it is named for
    the layer shown and taken at that layer's settings, whichever it is."""
    for layer in session.get_channel_configs():
        session.set_channel_settings(layer, acquire=None)
    session.set_channel_settings(LED0, acquire='image')
    protocol = session.new_protocol()
    while protocol.num_steps > 1:
        session.delete_step(protocol, protocol.num_steps - 1)
    runner = session.protocol_runner
    runner.start_single_scan(
        protocol=protocol,
        parent_dir=str(tmp_path / 'runs'),
        enable_image_saving=False,
    ).result(timeout=120)

    name, record = _still(session)

    shown = session.shown_channel.channel
    assert f'_{shown}_' in name
    assert _settings_of(record) == _stored(shown)


def test_a_typed_value_is_the_next_stills(session):
    session.set_channel_settings('BF', exposure_ms=12.0)

    _name, record = _still(session)

    assert _settings_of(record) == (12.0, _BF['gain_db'])


def test_an_inverted_auto_gain_range_does_not_stop_a_still_whose_layer_does_not_arm_it(session):
    # Two writes each bound allows leave the range inverted; a still named for
    # its layer holds it, and the hold arms nothing on a layer with auto-gain
    # off.
    session.set_setting('auto_gain.max_gain_db', 2.0)
    session.set_setting('auto_gain.min_gain_db', 10.0)

    still = session.capture_still(channel='BF')

    assert _settings_of(still.record) == _stored('BF')


def test_a_still_pressed_as_the_shown_layer_changes_is_one_layers(session):
    """Pressed from the shown-channel listener: after the show has changed the
    name and before its camera half has run. Taken first on the camera lane,
    the still holds the new layer itself."""
    pressed = []

    def press(_shown):
        pressed.append(session.manual_capture.start_save_still(bullseye=False, crosshairs=False))

    session.add_shown_channel_listener(press)
    try:
        session.show_channel(LED0)
    finally:
        session.remove_shown_channel_listener(press)
    (still,) = pressed[0].result(timeout=30)
    record = still.record

    assert f'_{LED0}_' in still.file.name
    assert _settings_of(record) == _stored(LED0)


def test_a_raw_camera_write_stands_and_the_record_says_no_layer(session):
    session.scope.camera.set_exposure_ms(30.0)

    name, record = _still(session)

    assert '_BF_' in name
    assert _settings_of(record) == (30.0, _BF['gain_db'])
    assert record.held_channel is None


def test_the_saved_file_states_the_layer_the_camera_held(session):
    """The file, not only the frame's record: a reader of the image knows
    whether its settings were a layer's, and whose."""
    from _lumascope.modules.image_utils import read_file_record

    session.show_channel(LED0)
    session.light_shown_channel(True)
    held = (
        session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        .result(timeout=30)[0]
        .file
    )
    session.light_shown_channel(False)
    session.scope.camera.set_exposure_ms(30.0)
    raw = (
        session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        .result(timeout=30)[0]
        .file
    )

    held_saved = read_file_record(held)
    raw_saved = read_file_record(raw)
    assert (held_saved.get('held_a_channel'), held_saved.get('held_channel')) == (
        True,
        LED0,
    ), held_saved
    assert (raw_saved.get('held_a_channel'), 'held_channel' in raw_saved) == (
        False,
        False,
    ), raw_saved


def _show_lit(session, layer, ma):
    session.set_channel_settings(layer, illumination_ma=ma)
    session.show_channel(layer)
    session.light_shown_channel(True)


@pytest.mark.slow
def test_a_still_one_led_lit_states_its_current_in_both_fields(session):
    from _lumascope.modules.image_utils import read_file_record

    _show_lit(session, LED1, 75.0)

    (still,) = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
        timeout=30
    )

    saved = read_file_record(still.file)
    assert saved.get('illumination_by_channel_ma') == {LED1: 75.0}, saved
    assert saved.get('illumination_ma') == 75.0


@pytest.mark.slow
def test_an_led_left_on_at_0_ma_neither_names_a_still_nor_is_recorded(session):
    """The board takes 0 mA as off, and so does the frame's record: an LED
    left on at 0 mA is no other light, and the file states the one that lit
    the still."""
    from _lumascope.modules.image_utils import read_file_record

    _show_lit(session, LED1, 100.0)
    session.scope.illumination.led_on(LED0, 0.0)

    (still,) = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
        timeout=30
    )

    saved = read_file_record(still.file)
    assert f'_{LED1}_' in still.file.name, still.file.name
    assert saved.get('channel') == LED1
    assert saved.get('illumination_by_channel_ma') == {LED1: 100.0}, saved


def test_a_composite_states_no_lit_layer_of_its_inputs(session):
    from _lumascope.modules import image_utils
    from _lumascope.modules.image_utils import build_postproc_output_metadata

    _show_lit(session, LED0, 100.0)
    (still,) = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
        timeout=30
    )

    composite = build_postproc_output_metadata(
        [image_utils.read_file_record(still.file)],
        'Composite',
        significant_bits=8,
        adds_frames=False,
    )

    assert 'illumination_by_channel_ma' not in composite
    assert 'illumination_ma' not in composite


def test_a_still_that_would_change_a_recordings_layer_is_refused(session):
    recording = session.manual_recording.start()
    try:
        # Camera settings stay open during a recording; another layer's put
        # on the camera means a still of the shown layer would change them.
        session.apply_channel_camera(LED0)
        assert session.scope.camera.get_held_channel() == LED0

        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
                timeout=30
            )

        assert refused.value.reason == 'scope_held'
        assert refused.value.holder == 'recording'
        assert session.scope.camera.get_held_channel() == LED0
    finally:
        recording.stop()
        recording.result(timeout=60)


def test_a_still_during_a_recording_on_the_held_layer_is_taken(session):
    recording = session.manual_recording.start()
    try:
        name, record = _still(session)
    finally:
        recording.stop()
        recording.result(timeout=60)

    assert '_BF_' in name
    assert _settings_of(record) == _stored('BF')


@pytest.mark.slow
def test_a_shown_layer_that_never_settles_fails_the_still_within_one_budget(session, monkeypatch):
    controller = session.manual_capture
    # a stand-in by design: a layer shown anew faster than a capture takes is
    # a race the simulated scope cannot be made to win on every run
    shown = iter([LED0, LED1] * 1000)
    monkeypatch.setattr(controller, '_shown_channel', lambda: next(shown))

    with pytest.raises(CaptureFailedError) as failed:
        controller.start_save_still(bullseye=False, crosshairs=False).result(timeout=60)

    assert failed.value.reason == 'deadline_expired'


def test_a_running_still_holds_its_layer_when_the_scope_is_taken_meanwhile(session, monkeypatch):
    """A still whose lane task has started is taken when an activity takes the
    scope meanwhile: its hold is part of the still the lane admitted, not a
    new request admitted again against the holder. (A still still queued when
    the scope is taken is refused by the lane, as ``start_save_still`` says.)"""
    controller = session.manual_capture
    taken = []
    reads = []
    real_shown_layer = controller._shown_channel

    def shown_layer_after_the_scope_is_taken():
        # a stand-in by design: the scope is taken at the one point inside the
        # running still where the timing can be made exact. The first read
        # sizes the caller's bound at the call; the second is the still's own,
        # on the lane.
        reads.append(1)
        if len(reads) == 2:
            taken.append(session._activity_claim.try_claim('diagnostic'))
        return real_shown_layer()

    session.show_channel(LED0)
    session.light_shown_channel(True)
    monkeypatch.setattr(controller, '_shown_channel', shown_layer_after_the_scope_is_taken)
    try:
        (still,) = controller.start_save_still(bullseye=False, crosshairs=False).result(timeout=30)
    finally:
        taken[0].release()
    record = still.record

    assert taken[0] is not None
    assert f'_{LED0}_' in still.file.name
    assert _settings_of(record) == _stored(LED0)
