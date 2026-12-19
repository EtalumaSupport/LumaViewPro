# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Capture button shows a failed still as a sentence, once.

The session's capture raises, at the call or when its operation settles; the
button returns the operation to the request routine, which hands either to
the one reporter, and only displays. A refusal carries a
reason code for callers that branch on it, and its sentence for the person --
a user never reads 'scope_held'.
"""

import concurrent.futures
import sys
import threading
import types
from unittest.mock import MagicMock

import pytest

from _lumascope.modules.exceptions import (
    CaptureFailedError,
    HardwareCommandRefusedError,
)
from _lumascope.modules.operation import Operation

_WAIT_S = 10.0


@pytest.fixture
def button_ctx():
    import _lumascope.modules.app_context as _app_ctx

    # a stand-in by design: the subject is the button, which catches what
    # the still raises or settles with; the session is its collaborator.
    ctx = MagicMock()
    ctx.scope_display.use_bullseye = True
    ctx.scope_display.use_crosshairs = False
    original = _app_ctx.ctx
    _app_ctx.ctx = ctx
    # Headless, no UI dispatcher: a settled still's post runs at once.
    try:
        yield ctx
    finally:
        _app_ctx.ctx = original


def _settled_with(exc):
    still = Operation()
    concurrent.futures.Future.set_exception(still, exc)
    return still


def _after_the_callbacks_handed_so_far():
    """Wait for every done-callback handed so far: they run in order, on one thread."""
    ran = threading.Event()
    marker = Operation()
    concurrent.futures.Future.set_result(marker, None)
    marker.add_done_callback(lambda _done: ran.set())
    assert ran.wait(_WAIT_S), 'the callback thread never reached the marker'


def _press(button_ctx, *, raises=None, settles=None):
    from ui.composite_capture import CompositeCapture

    capture = button_ctx.session.manual_capture.start_save_still
    if raises is not None:
        capture.side_effect = raises
    else:
        capture.return_value = settles
    CompositeCapture.live_capture(object())
    _after_the_callbacks_handed_so_far()


def _one_notice(centre_posts):
    assert len(centre_posts) == 1, f'expected one notice, got {centre_posts}'
    return centre_posts[0]


@pytest.mark.parametrize('reason', ['scope_held', 'capture_in_flight'])
def test_a_refusal_reads_as_a_sentence(button_ctx, centre_posts, reason):
    _press(
        button_ctx, raises=HardwareCommandRefusedError(reason, 'manual_capture.start_save_still')
    )

    body = _one_notice(centre_posts).detail
    assert reason not in body
    assert body.endswith('.')


def test_a_diagnostics_refusal_shows_its_own_title_and_words(button_ctx, centre_posts):
    refused = HardwareCommandRefusedError(
        'scope_held', 'manual_capture.start_save_still', 'diagnostic'
    )
    _press(button_ctx, raises=refused)

    notice = _one_notice(centre_posts)
    assert notice.title == refused.title
    assert notice.detail == str(refused)


def test_a_capture_failure_shows_the_captures_own_words(button_ctx, centre_posts):
    failed = CaptureFailedError('no_frame')
    _press(button_ctx, settles=_settled_with(failed))

    notice = _one_notice(centre_posts)
    assert notice.title == 'Capture Failed'
    assert notice.detail == str(failed)


@pytest.mark.parametrize(
    'sim_session', [{'microscope': 'LS850', 'objective_confirmed': None}], indirect=True
)
def test_a_still_with_no_objective_confirmed_is_shown_once(gui_ctx, centre_posts, monkeypatch):
    """The still's own operation refuses it, after the press returned; the press's request tells it."""
    from ui.composite_capture import CompositeCapture

    monkeypatch.setattr(sys.modules['kivy.app'].App, 'get_running_app', lambda: None)
    gui_ctx.scope_display = types.SimpleNamespace(use_bullseye=False, use_crosshairs=False)
    settled = threading.Event()
    real_start = gui_ctx.session.manual_capture.start_save_still

    def start_save_still(**kwargs):
        still = real_start(**kwargs)
        still.add_done_callback(lambda _done: settled.set())
        return still

    # Watched, not replaced: the press is told when its real still settles.
    monkeypatch.setattr(gui_ctx.session.manual_capture, 'start_save_still', start_save_still)

    CompositeCapture.live_capture(object())
    assert settled.wait(_WAIT_S), 'the still never settled'
    # The press's report is the still's next done-callback, handed by its
    # settling thread after this one: wait for it, then for every one handed with it.
    assert centre_posts.wait_for(lambda n: n.category == 'UI:LIVE_CAPTURE', _WAIT_S)
    _after_the_callbacks_handed_so_far()

    shown = [(n.category, n.reason) for n in centre_posts if n.shown]
    assert shown == [('UI:LIVE_CAPTURE', 'objective_not_confirmed')]


def test_anything_else_is_not_shown_raw(button_ctx, centre_posts):
    _press(button_ctx, settles=_settled_with(KeyError('live_folder')))

    assert 'live_folder' not in _one_notice(centre_posts).detail


def test_the_button_hands_the_member_the_overlays_asked_for_and_the_stills_hold(button_ctx):
    from ui.composite_capture import CompositeCapture
    from ui.ui_helpers import show_captured_still

    CompositeCapture.live_capture(object())

    kwargs = button_ctx.session.manual_capture.start_save_still.call_args.kwargs
    events = kwargs.pop('events')
    assert kwargs == {
        'bullseye': True,
        'crosshairs': False,
    }
    assert events.frame_captured is show_captured_still


def test_a_saved_still_shows_nothing(button_ctx, centre_posts, tmp_path):
    done = Operation()
    # a stand-in by design: the button reads only whether the still settled.
    concurrent.futures.Future.set_result(
        done, [types.SimpleNamespace(file=tmp_path / 'Manual' / 'live_A1_BF_000001.tiff')]
    )
    _press(button_ctx, settles=done)

    assert centre_posts == []
