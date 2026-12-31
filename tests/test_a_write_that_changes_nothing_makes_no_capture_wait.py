# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A gain or exposure the camera already holds is not sent, and no capture waits for it.

Every protocol step writes its gain and its exposure, changed or not, and a
capture waits out each write: a frame of light on the sample, every image, for
a change that did not happen. ``CameraAPI`` decides it, from the last request
that landed, the camera read now, and its auto modes known to be off. Anything
less certain is sent and waited for, so a frame at a value nobody asked for is
never saved as good.
"""

from __future__ import annotations

import dataclasses

import pytest

from _lumascope.drivers.exceptions import CameraNoAnswerError
from _lumascope.modules.exceptions import CameraSettingFailedError, ValueClampedNotice
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode
from _lumascope.modules.lumascope_api.imaging import ImagingAPI
from _lumascope.modules.scope_session import ScopeSession
from tests.count_runs import _over_a_well, _saved
from tests.scope_fakes import (
    bind_settings_like_a_session,
    build_scope,
    home_sim_scope,
    wait_for_auto_gain_to_hold,
)
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0

_ARM = AutoGainSettings(target_brightness=0.8, min_gain_db=0.0, max_gain_db=20.0)

# The step a U3-34L sets its exposure on, near enough: no request lands on it.
_STEP_US = 7.43


def _waits(camera) -> tuple[int, int]:
    """How many gain and exposure changes a capture has been made to wait for."""
    counts = camera._frame_validity.invalidation_counts
    return counts.get('gain', 0), counts.get('exposure', 0)


def _count_sends(monkeypatch, driver) -> list[str]:
    """Each gain and exposure the API hands the camera from here on, by setting."""
    sent = []
    for name in ('gain', 'exposure_t'):
        send = getattr(driver, name)
        monkeypatch.setattr(
            driver, name, lambda value, send=send, name=name: (sent.append(name), send(value))[1]
        )
    return sent


@pytest.fixture
def camera(sim_scope):
    """The simulated camera, streaming, last asked for 3 dB and 20 ms."""
    sim_scope.imaging.enable_streaming()
    sim_scope.camera.apply(gain_db=3.0, exposure_ms=20.0)
    return sim_scope.camera


def test_the_same_request_again_sends_nothing_and_is_not_waited_for(sim_scope, camera, monkeypatch):
    sent = _count_sends(monkeypatch, sim_scope._camera_driver)
    before = _waits(camera)

    answered = camera.apply(gain_db=3.0, exposure_ms=20.0)

    assert sent == []
    assert _waits(camera) == before
    assert (answered.gain_db, answered.exposure_ms) == pytest.approx((3.0, 20.0))


def test_a_camera_that_rounds_is_not_sent_the_same_request_twice(sim_scope, camera, monkeypatch):
    # A stand-in by design: the simulated camera takes every exposure exactly.
    driver = sim_scope._camera_driver
    takes = driver.exposure_t
    monkeypatch.setattr(
        driver, 'exposure_t', lambda ms: takes(round(ms * 1000 / _STEP_US) * _STEP_US / 1000)
    )
    taken = camera.set_exposure_ms(0.1003)
    assert taken != 0.1003, 'the test needs a camera that rounds'
    sent = _count_sends(monkeypatch, driver)
    before = _waits(camera)

    assert camera.set_exposure_ms(0.1003) == taken

    assert sent == []
    assert _waits(camera) == before


def test_the_old_values_after_auto_gain_moved_the_camera_are_sent_and_waited_for(sim_scope, camera):
    sim_scope.illumination.led_on(channel=LED0, illumination_ma=50)
    # The ceiling keeps the loop's frames short.
    camera.set_auto_gain(CameraAutoMode.CONTINUOUS, dataclasses.replace(_ARM, max_exposure_ms=50.0))
    wait_for_auto_gain_to_hold(sim_scope)
    camera.set_auto_gain(CameraAutoMode.OFF)
    moved = (camera.read_gain_db(), camera.read_exposure_ms())
    assert moved != (3.0, 20.0), 'the test needs auto-gain to have moved the camera'
    before = _waits(camera)

    camera.apply(gain_db=3.0, exposure_ms=20.0)

    assert (camera.read_gain_db(), camera.read_exposure_ms()) == pytest.approx((3.0, 20.0))
    waited = tuple(now > then for then, now in zip(before, _waits(camera), strict=True))
    assert waited == (moved[0] != 3.0, moved[1] != 20.0)


def test_a_request_under_a_one_shot_that_may_still_run_is_sent_and_waited_for(camera):
    camera.auto_gain_once(_ARM)
    before = _waits(camera)

    camera.apply(gain_db=3.0, exposure_ms=20.0)

    assert _waits(camera) == (before[0] + 1, before[1] + 1)


def test_the_earlier_request_after_a_write_that_failed_is_sent_and_waited_for(sim_scope, camera):
    not_waited_for = []
    for answer, count in (('raise', 1), ('no_answer', 2)):
        sim_scope.simulation.refuse_camera_write('gain', answer, count)
        with pytest.raises(CameraSettingFailedError):
            camera.set_gain_db(9.0)
        before = _waits(camera)

        camera.set_gain_db(3.0)

        if _waits(camera) != (before[0] + 1, before[1]):
            not_waited_for.append(answer)
    assert not_waited_for == []


def test_a_classics_exposure_after_one_that_landed_unanswered_goes_back(monkeypatch):
    """The Classic's exposure reads back from its driver's own record, which a
    write not answered leaves alone: the sensor holds the new exposure while
    the read still shows the old one."""
    scope = build_scope(simulate=True, sim_model='LS620')
    try:
        bind_settings_like_a_session(scope)
        scope.imaging.enable_streaming()
        camera = scope.camera
        sensor, unanswered = {}, []
        # A stand-in by design: the simulated Classic takes no camera fault
        # ('not_injectable_on_board'), so it goes in at the sensor's register write.
        device = scope._camera_driver._fx2
        write = device.sensor_reg_write

        def answers_or_not(register, value):
            write(register, value)
            sensor[register] = value
            if unanswered:
                unanswered.pop()
                raise CameraNoAnswerError('timed out after it landed')

        monkeypatch.setattr(device, 'sensor_reg_write', answers_or_not)
        camera.set_exposure_ms(20.0)
        at_20_ms = dict(sensor)
        unanswered[:] = [True, True]
        with pytest.raises(CameraSettingFailedError):
            camera.set_exposure_ms(200.0)
        assert sensor != at_20_ms, 'the test needs the unanswered write to have landed'
        before = _waits(camera)

        camera.set_exposure_ms(20.0)

        assert sensor == at_20_ms
        assert _waits(camera) == (before[0], before[1] + 1)
    finally:
        scope.imaging.disable_streaming()
        scope.disconnect()


def test_a_still_after_a_write_not_sent_is_matched_to_the_exposure_set(
    sim_scope, camera, monkeypatch
):
    """A camera that states an effective exposure is read by it, while its
    frames report the exposure set: matched against the reading, every frame
    after a write not sent would be refused."""
    # A stand-in by design: the simulated camera states no effective exposure.
    driver = sim_scope._camera_driver
    read = driver.get_exposure_t
    monkeypatch.setattr(driver, 'get_exposure_t', lambda: read() + 0.008)
    camera.set_exposure_ms(30.0)
    before = _waits(camera)

    assert camera.set_exposure_ms(30.0) == pytest.approx(30.0)

    assert _waits(camera) == before
    assert camera.exposure_ms == pytest.approx(30.0)
    still = sim_scope.imaging.capture_still(accept_dark=True)
    assert still.record.exposure_ms == pytest.approx(30.0)


def test_a_value_past_the_range_is_told_each_time_it_is_asked(camera, center_posts):
    limits = camera.setting_limits
    past = {
        'gain_db': (camera.set_gain_db, limits.max_gain_db + 5.0),
        'exposure_ms': (camera.set_exposure_ms, limits.max_exposure_ms * 3),
    }
    told = {}
    for setting, (write, value) in past.items():
        before = len(center_posts)
        write(value)
        write(value)
        told[setting] = [post.reason for post in center_posts[before:]]
    assert told == dict.fromkeys(past, [ValueClampedNotice.reason] * 2)


def test_a_change_still_owed_keeps_its_place(sim_scope, camera):
    validity = camera._frame_validity
    camera.set_gain_db(4.0)
    began_at = validity.changes()['gain'].at_seq
    # A frame delivered between the two asks, so a change begun again would
    # begin at a later one.
    assert sim_scope._camera_driver.grab_new_capture(timeout_s=5.0) is not None

    camera.set_gain_db(4.0)

    assert validity.changes()['gain'].at_seq == began_at


def test_a_z_stack_waits_for_its_gain_and_exposure_on_the_first_slice_only(tmp_path, monkeypatch):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(session.scope)
        session.set_channel_settings('BF', acquire='image', exposure_ms=20.0)
        session.set_setting('zstack.step_size_um', 10.0)
        session.set_setting('zstack.range_um', 30.0)
        _over_a_well(session)
        camera = session.scope.camera
        camera.apply(gain_db=5.0, exposure_ms=50.0)
        before = _waits(camera)
        at_each_still = []
        still = ImagingAPI.capture_still
        monkeypatch.setattr(
            ImagingAPI,
            'capture_still',
            lambda self, *args, **kwargs: (
                at_each_still.append(_waits(camera)),
                still(self, *args, **kwargs),
            )[1],
        )

        _saved(tmp_path, lambda: session.protocol_runner.start_zstack(channel='BF'))

        assert at_each_still == [(before[0] + 1, before[1] + 1)] * 4
    finally:
        session.shutdown()
