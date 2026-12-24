# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A camera call made behind a long healthy command waits its turn and lands.

The call's bound counted from the moment it was made, so a gain set during a
long summed still was told it had not finished while the still was healthy;
it then landed on the camera with the store holding the old value. Each
camera command states its cost to the lane, and the bound counts from the
call's own turn.
"""

import threading

import pytest

from _lumascope.modules.lumascope_api.camera import CameraAPI
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0

_WAIT_S = 30.0
# The write's bound is 5 s; shortened so a test need not outlast it.
_SHORT_BOUND_S = 0.5
_PAST_THE_BOUND_S = 1.5


@pytest.fixture
def session(tmp_path, monkeypatch):
    built = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(built.scope)
        built.set_channel_settings(LED0, exposure_ms=200.0, gain_db=1.0, frames_summed=8)
        built.show_channel(LED0)
        monkeypatch.setattr(CameraAPI, '_CAMERA_WRITE_TIMEOUT_S', _SHORT_BOUND_S)
        yield built
    finally:
        built.shutdown()


def _gain_everywhere(session) -> tuple[float, float]:
    return session.settings[LED0]['gain_db'], session.scope.camera.read_gain_db()


@pytest.mark.slow
def test_a_gain_set_during_a_long_still_lands_in_the_store_and_the_camera(session):
    still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)

    session.set_channel_settings(LED0, gain_db=5.0)

    assert still.done() or not session.manual_capture.being_taken
    assert _gain_everywhere(session) == pytest.approx((5.0, 5.0))
    (saved,) = still.result(timeout=_WAIT_S)
    assert saved.record.gain_db == pytest.approx(1.0)


@pytest.mark.slow
def test_a_gain_set_behind_a_slow_frame_size_change_lands(session, monkeypatch):
    # a stand-in by design: a grab restart of seconds, which the simulated
    # camera has no slow mode for; the driver's own write still runs.
    driver = session.scope._camera_driver
    resizing, finish = threading.Event(), threading.Event()
    real = driver.set_frame_size

    def slow_restart(width, height):
        resizing.set()
        finish.wait(_WAIT_S)
        return real(width, height)

    monkeypatch.setattr(driver, 'set_frame_size', slow_restart)
    size = session.scope.camera.frame_size
    resize = threading.Thread(
        target=lambda: session.scope.camera.set_frame_size(size.width // 2, size.height // 2)
    )
    resize.start()
    assert resizing.wait(_WAIT_S)
    threading.Timer(_PAST_THE_BOUND_S, finish.set).start()

    session.set_channel_settings(LED0, gain_db=5.0)

    resize.join(_WAIT_S)
    assert _gain_everywhere(session) == pytest.approx((5.0, 5.0))
