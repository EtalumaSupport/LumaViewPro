# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A still is saved on the channel, and under the light, it was asked for.

Another channel shown while a lit still was being taken put that channel's
LED under it: the still was lost, or an image of the other channel was
saved in its place. The change is refused instead, as a recording refuses
it, before any LED changes; so is a light of a dark LED. An LED off always
works, and the channel is free again once only the files are left to write.

A client's still (``ScopeSession.capture_still``) that names its channel keeps
it the same way. One that names none is the camera and the LEDs as they are,
so the channel may change under it; and a dark LED may be lit under either.
"""

import threading

import pytest

from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.image_utils import read_file_record
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.still_drives import (
    STILL_WAIT_S,
    a_clients_still_being_taken,
    a_still_being_taken,
    lane_held,
)
from tests.stock_channels import LED0


@pytest.fixture
def session(tmp_path):
    built = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        home_sim_scope(built.scope)
        built.show_channel(LED0)
        yield built
    finally:
        built.shutdown()


def test_another_channel_is_refused_and_the_still_is_saved_on_its_own(session):
    session.light_shown_channel(True)
    lit = session.scope.illumination.led_states

    with a_still_being_taken(session) as still:
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.show_channel('BF')
        assert (refused.value.reason, refused.value.member) == (
            'capture_in_flight',
            'show_channel',
        )
        assert session.scope.illumination.led_states == lit
        assert session.shown_channel.channel == LED0
        assert session.manual_capture.being_taken

    (saved,) = still.result(timeout=STILL_WAIT_S)
    assert saved.channel == LED0
    assert read_file_record(saved.file)['channel'] == LED0
    # The refusal left nothing behind: the change it refused is taken now.
    assert session.show_channel('BF').channel == 'BF'


def test_a_dark_led_is_not_lit_under_a_still(session):
    with a_still_being_taken(session):
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.light_shown_channel(True)
        assert refused.value.reason == 'capture_in_flight'
        assert not session.shown_channel.lit


def test_the_light_goes_off_at_once_during_a_still(session):
    session.light_shown_channel(True)
    dark = threading.Event()
    session.add_shown_channel_listener(lambda shown: None if shown.lit else dark.set())
    # Its camera half waits for the still, so the call is made off this thread.
    answered = []
    off = threading.Thread(target=lambda: answered.append(session.light_shown_channel(False)))

    with a_still_being_taken(session):
        off.start()
        assert dark.wait(2.0), 'the LED stayed lit behind the still'
        assert not session.shown_channel.lit
        assert not answered, 'the call returned before the camera was free'
    off.join(STILL_WAIT_S)
    assert [shown.lit for shown in answered] == [False]


def test_the_channel_may_change_while_only_the_files_are_left(session):
    with lane_held(session.file_io_executor):
        still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        # The camera lane serves in order: this runs once the still's camera
        # stage has ended.
        after_the_stage = threading.Event()
        session.camera_executor.put(IOTask(action=after_the_stage.set))
        assert after_the_stage.wait(STILL_WAIT_S)

        assert session.manual_capture.in_flight
        assert not session.manual_capture.being_taken
        assert session.show_channel('BF').channel == 'BF'

    (saved,) = still.result(timeout=STILL_WAIT_S)
    assert saved.channel == LED0


def test_a_still_refused_at_its_call_leaves_the_channel_free(session):
    held = session._activity_claim.try_claim('diagnostic')
    try:
        # Asked from a thread outside the taking, as a person's press is.
        answers = []

        def ask():
            try:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            except HardwareCommandRefusedError as refusal:
                answers.append(refusal.reason)

        asking = threading.Thread(target=ask)
        asking.start()
        asking.join(STILL_WAIT_S)
        assert answers == ['scope_held']
    finally:
        held.release()

    assert not session.manual_capture.being_taken
    assert session.show_channel('BF').channel == 'BF'


def test_another_channel_is_refused_while_a_client_takes_a_still_of_the_shown_one(session):
    session.light_shown_channel(True)
    lit = session.scope.illumination.led_states

    with a_clients_still_being_taken(session, LED0) as still:
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.show_channel('BF')
        assert (refused.value.reason, refused.value.member) == (
            'capture_in_flight',
            'show_channel',
        )
        assert session.scope.illumination.led_states == lit
        assert session.shown_channel.channel == LED0

    assert still.result(timeout=STILL_WAIT_S).record.held_channel == LED0
    assert session.show_channel('BF').channel == 'BF'


def test_the_channel_may_change_under_a_clients_still_that_names_none(session):
    with a_clients_still_being_taken(session, None) as still:
        assert session.show_channel('BF').channel == 'BF'
    still.result(timeout=STILL_WAIT_S)


def test_a_dark_led_may_be_lit_under_a_clients_still(session):
    with a_clients_still_being_taken(session, LED0) as still:
        assert session.light_shown_channel(True).lit
    assert still.result(timeout=STILL_WAIT_S).record.held_channel == LED0


def test_a_clients_still_that_is_refused_leaves_the_channel_free(session):
    # Refused inside the capture, by the scope's holder, not at its arguments.
    held = session._activity_claim.try_claim('diagnostic')
    try:
        with a_clients_still_being_taken(session, LED0) as still:
            pass
        with pytest.raises(HardwareCommandRefusedError) as refused:
            still.result(timeout=STILL_WAIT_S)
        assert refused.value.reason == 'scope_held'
    finally:
        held.release()

    assert session.show_channel('BF').channel == 'BF'
