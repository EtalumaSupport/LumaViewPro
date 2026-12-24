# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the live display posts for a held-up UI thread stays bounded, and a saved frame keeps its hold.

A field LS850T's UI thread stopped for four days with live view on. The
display thread kept posting the engineering validity dot, one Kivy callback
per frame, and the no-camera indicator once per loop while its gate waited
on the UI thread: 0.7M to 74M objects, 8.7 GB, and 10,451 indicator lines
replayed in under a second when it ran again. Each kind of update the
display posts now has one pending callback, running the newest state.

A saved protocol frame is handed over on the run's thread and rendered and
posted on the display thread, the newest only. A live frame already
rendering when the hold began was posted after it and drawn over it; a live
blit now draws nothing while the hold is in force.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from _lumascope.lib.build_files import build_file
from _lumascope.modules.ui_queue import UiDispatcher, ui_backlog
from _lumascope.modules.lumascope_api._lumascope import Lumascope
from _lumascope.modules.scope_display_thread import STATUS_NOT_READY, STATUS_OK
from _lumascope.modules.run_events import FrameCaptured
from _lumascope.modules.scope_session import ScopeSession
from ui.scope_display import HeldFrame, ScopeDisplay

_FRAMES = 30
_HELD = HeldFrame(60, 'BF', label=None)


class _Held:
    """A UI thread that is held up: callbacks queue until the test runs them."""

    def __init__(self):
        self.queue = []

    def schedule(self, func, timeout):
        self.queue.append(func)

    def run(self):
        queue, self.queue = self.queue, []
        for func in queue:
            func(0)


@pytest.fixture
def held():
    ui = _Held()
    ScopeSession.set_ui_dispatcher(UiDispatcher(schedule=ui.schedule, thread=None))
    yield ui
    ScopeSession.set_ui_dispatcher(None)


@pytest.fixture
def display(gui_ctx):
    gui_ctx.session.set_engineering_mode(True)
    # a stand-in by design: the layer panel is a Kivy widget tree, which
    # never runs here; with no layer open the stats have nowhere to show.
    gui_ctx.image_settings = SimpleNamespace(channel_control_lookup=lambda channel: None)
    # The stub base has no canvas, bindings or layout; the instance gets
    # them first, a 100 px box for the overlays to place themselves in.
    # a stand-in by design: the viewer is a Kivy widget; the subject is the
    # display, which tells it what it drew.
    gui_ctx.viewer = MagicMock()
    widget = ScopeDisplay.__new__(ScopeDisplay)
    widget.canvas = MagicMock()
    widget.bind = MagicMock()
    widget.norm_image_size = (100, 100)
    widget.center_x = widget.center_y = 50
    ScopeDisplay.__init__(widget)
    return widget


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def display_log():
    handler = _Lines()
    logger = logging.getLogger('LVP.ui.scope_display')
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler.lines
    logger.removeHandler(handler)
    logger.setLevel(level)


def _shown_frames(gui_ctx, display, monkeypatch, count):
    """Run the real display loop until it has rendered ``count`` frames, then stop it."""
    thread = gui_ctx.scope_display_thread
    rendered = []
    enough = threading.Event()
    render = display._render_one_frame

    def rendering(**kwargs):
        status = render(**kwargs)
        if status == STATUS_OK:
            rendered.append(1)
            if len(rendered) >= count:
                enough.set()
        return status

    monkeypatch.setattr(display, '_render_one_frame', rendering)
    thread.update_channel_config(open_channel='BF')
    thread.start(display, fps=0)
    try:
        assert enough.wait(30), f'the display rendered {len(rendered)} of {count} frames'
    finally:
        thread.stop()


def test_a_held_ui_thread_holds_one_post_per_kind_and_shows_the_last_state(
    gui_ctx, display, held, display_log, monkeypatch
):
    _shown_frames(gui_ctx, display, monkeypatch, _FRAMES)
    # The frame, the live view's indicator, the validity dot and the
    # engineering stats: one entry each in the dispatcher's queue, however
    # many frames were rendered, and one drain asked of the UI thread.
    assert (ui_backlog(), len(held.queue)) == (4, 1), f'after {_FRAMES} frames'

    gui_ctx.scope.simulation.remove_camera()
    for _ in range(100):
        display._render_one_frame(open_channel='BF')
    assert (ui_backlog(), len(held.queue)) == (4, 1), 'after the camera left'

    held.run()
    assert display.source == build_file('data/icons/camera_to_USB.png')
    shown = [line for line in display_log if 'no-camera indicator' in line]
    assert len(shown) == 1, display_log
    assert not [line for line in display_log if 'restored' in line], display_log


def test_a_display_started_with_no_camera_shows_the_indicator(gui_ctx, display, held):
    gui_ctx.scope.simulation.remove_camera()
    display._render_one_frame(open_channel=None)
    held.run()
    assert display.source == build_file('data/icons/camera_to_USB.png')


def test_a_camera_that_returns_restores_the_live_view_once(
    gui_ctx, display, held, display_log, monkeypatch
):
    # a stand-in by design: the simulator's removed camera does not come
    # back (``SimulationAPI.remove_camera``), so its return is a simulator
    # gap; the presence the display reads is set here.
    present = [True]
    monkeypatch.setattr(Lumascope, 'camera_connected', property(lambda self: present[0]))

    display._render_one_frame(open_channel=None)
    held.run()
    assert display.source == ''
    assert not [line for line in display_log if 'restored' in line], display_log

    present[0] = False
    display._render_one_frame(open_channel=None)
    held.run()
    present[0] = True
    for _ in range(20):
        display._render_one_frame(open_channel=None)
    held.run()
    assert display.source == ''
    restored = [line for line in display_log if 'live view restored' in line]
    assert len(restored) == 1, display_log


def _frame(value):
    return np.full((4, 4), value, dtype=np.uint8)


def _drawn(display):
    """The bytes last put on the display's mono texture."""
    return display._mono_texture.blit_buffer.call_args.args[0]


class _NoLiveView:
    # a stand-in by design: the subject is the held frame the display thread
    # renders; a live render would post frames of its own.
    def _render_one_frame(self, **_kwargs):
        return STATUS_NOT_READY


_RENDER_WAIT_S = 10.0


def _render_held(gui_ctx, display, monkeypatch):
    """Run the display thread until it has posted the held frame handed to it, then stop it."""
    posted = threading.Event()
    post = display.post_held_frame

    def posting(show):
        post(show)
        posted.set()

    monkeypatch.setattr(display, 'post_held_frame', posting)
    thread = gui_ctx.scope_display_thread
    thread.start(_NoLiveView(), fps=30)
    try:
        assert posted.wait(_RENDER_WAIT_S), 'the display thread posted no held frame'
    finally:
        thread.stop()
        monkeypatch.setattr(display, 'post_held_frame', post)


def test_the_run_thread_only_hands_its_saved_frame_over(gui_ctx, display, held):
    """The hold starts on the run's thread; nothing is rendered or posted there."""
    display.hold_protocol_saved_image(_frame(5), 1, 8, 8, held=_HELD)
    assert ui_backlog() == 0, 'the saved frame was rendered on the run thread'
    assert gui_ctx.scope_display_thread.protocol_hold_in_force


def test_a_sum_is_shown_against_one_frames_white(gui_ctx, display, held, monkeypatch):
    summed = np.full((4, 4), 255, dtype=np.uint16)
    display.hold_protocol_saved_image(summed, 3, 8, 8, held=_HELD)
    _render_held(gui_ctx, display, monkeypatch)
    held.run()
    assert _drawn(display) == np.full((4, 4), 255, dtype=np.uint8).tobytes()


def test_a_saved_frame_is_not_drawn_over_by_a_live_one_during_its_hold(
    gui_ctx, display, held, monkeypatch
):
    for value in range(50):
        display.hold_protocol_saved_image(_frame(value), 1, 8, 8, held=_HELD)
    _render_held(gui_ctx, display, monkeypatch)
    assert ui_backlog() == 1, f'{ui_backlog()} saved frames pending'

    # A live frame already rendering when the hold began is posted after
    # the saved one and runs after it.
    gen = display._current_generation()
    held.schedule(
        lambda dt: display.create_and_set_texture(
            _frame(200).tobytes(), (4, 4), generation=gen, held=None
        ),
        0,
    )
    held.run()
    assert display.frames_shown == 1
    assert _drawn(display) == _frame(49).tobytes()

    # The hold ends; the live view draws again.
    gui_ctx.scope_display_thread.bump_protocol_hold(0, label=None)
    display.create_and_set_texture(_frame(201).tobytes(), (4, 4), generation=gen, held=None)
    assert _drawn(display) == _frame(201).tobytes()


def test_a_saved_frame_and_derived_images_wait_as_one_held_frame(
    gui_ctx, display, held, monkeypatch
):
    # Post-processing's derived images and a run's saved frames are one state:
    # each waiting post holds a whole image, so only the newest waits.
    import ui.post_processing as post_processing

    gui_ctx.scope_display = display
    shown = []
    # a stand-in by design: the draw is Kivy's texture upload; the subject is the post.
    display.hold_derived_image = lambda image, bits, held_s, label: shown.append(int(image[0, 0]))
    display.hold_protocol_saved_image(_frame(1), 1, 8, 8, held=_HELD)
    _render_held(gui_ctx, display, monkeypatch)
    for value in range(50):
        post_processing.QuickEnhanceControls._queue_derived_image(None, _frame(value), 8)
    assert ui_backlog() == 1, f'{ui_backlog()} held frames pending'
    held.run()
    assert shown == [49]


def test_a_saved_frame_is_held_its_whole_time_from_its_draw(gui_ctx, display, held, monkeypatch):
    # The hold began on the run's thread when the frame was handed over, so
    # the time the post waited for a slow UI thread came out of it: here all
    # of it. Counted from the draw, the frame is held its whole time.
    display.hold_protocol_saved_image(_frame(7), 1, 8, 8, held=_HELD)
    _render_held(gui_ctx, display, monkeypatch)
    gui_ctx.scope_display_thread.bump_protocol_hold(0, label=None)  # the wait used it all
    held.run()
    assert _drawn(display) == _frame(7).tobytes()
    assert gui_ctx.scope_display_thread.protocol_hold_in_force


class _Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _hold_clock(monkeypatch):
    """The display thread's clock, by hand from here; its loop must be stopped."""
    import _lumascope.modules.scope_display_thread as scope_display_thread

    clock = _Clock()
    # The thread module's own name for the time module, so no other thread
    # sees the fake clock.
    monkeypatch.setattr(scope_display_thread, 'time', SimpleNamespace(monotonic=clock))
    return clock


def _held_for(gui_ctx, clock, seconds=1):
    """Whether the hold is in force just inside and just past ``seconds`` from now."""
    thread = gui_ctx.scope_display_thread
    start = clock.now
    clock.now = start + seconds - 0.1
    inside = thread.protocol_hold_in_force
    clock.now = start + seconds + 0.1
    return inside, thread.protocol_hold_in_force


def test_a_runs_saved_frame_is_held_a_second_from_its_draw(gui_ctx, display, held, monkeypatch):
    from ui.ui_helpers import show_captured_frame

    gui_ctx.scope_display = display
    show_captured_frame(FrameCaptured(_frame(9), 1, 8, 8, 'BF'))
    _render_held(gui_ctx, display, monkeypatch)
    clock = _hold_clock(monkeypatch)
    held.run()
    assert _drawn(display) == _frame(9).tobytes()
    assert gui_ctx.viewer.show_drawn.call_args.args == ('luminance', 'BF')
    assert gui_ctx.scope_display_thread.named_hold is None, "a run's frame is under the run's name"
    assert _held_for(gui_ctx, clock) == (True, False)


def test_a_still_is_held_the_users_time_from_its_draw(gui_ctx, display, held, monkeypatch):
    from ui.ui_helpers import show_captured_still

    gui_ctx.scope_display = display
    gui_ctx.session.set_setting('capture_shown_s', 5)
    show_captured_still(FrameCaptured(_frame(11), 1, 8, 8, 'BF'))
    _render_held(gui_ctx, display, monkeypatch)
    clock = _hold_clock(monkeypatch)
    held.run()
    assert _drawn(display) == _frame(11).tobytes()
    # Read after the draw's own bump: the label rides the frame, not the post.
    assert gui_ctx.scope_display_thread.named_hold == ('the captured still', 5.0)
    assert _held_for(gui_ctx, clock, seconds=5) == (True, False)


def test_a_merged_composite_is_held_the_users_time_in_its_own_colours(
    gui_ctx, display, held, monkeypatch, tmp_path
):
    # Two fluorescence channels, one dark: the merge populates one plane, and
    # the composite is still shown as the colour image its file holds.
    import concurrent.futures

    import pandas as pd
    import tifffile as tf

    import ui.image_utils_kivy as image_utils_kivy
    from _lumascope.modules import image_utils
    from _lumascope.modules.channel_record import release_colors
    from _lumascope.modules.composite_generation import CompositeGeneration
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.run_outcome import PendingRunOutcome, RunEnding
    from tests.stock_channels import LED1, LED2
    from ui.composite_capture import show_merged_composite

    rows = []
    for channel, value in ((LED2, 120), (LED1, 0)):
        tf.imwrite(str(tmp_path / f'{channel}.tiff'), np.full((8, 8), value, dtype=np.uint8))
        rows.append({'channel': channel, 'Filepath': f'{channel}.tiff'})
    merged = tmp_path / 'composite.tiff'
    built = CompositeGeneration._create_composite_image(
        path=tmp_path,
        df=pd.DataFrame(rows),
        brightness_thresholds_percent={},
        output_file_loc=merged,
        channel_colors=release_colors(),
    )
    assert built['status'] is True, built.get('error')
    pending = PendingRunOutcome()
    token = pending.arm(RunEnding('completed', 'completed', 'The run finished.'))
    pending.resolve(token, artifact_path=merged, merge_reason=None)
    run = Operation()
    concurrent.futures.Future.set_result(run, pending.wait(timeout_s=0))

    gui_ctx.scope_display = display
    gui_ctx.session.set_setting('capture_shown_s', 4)
    drawn = []
    # a stand-in by design: the draw is Kivy's texture upload; the subject is
    # what the display hands it.
    monkeypatch.setattr(
        image_utils_kivy, 'image_to_texture', lambda image, existing=None: drawn.append(image)
    )
    clock = _hold_clock(monkeypatch)
    show_merged_composite(run)
    held.run()

    rgb, _bits, _white = image_utils.load_pixels(merged, collapse_legacy_false_color=False)
    ((image,),) = [drawn]
    assert image.shape == (8, 8, 3)
    # The display edge turns a red-green-blue image into Kivy's order itself.
    assert (image == rgb).all(), 'the composite drawn is not its file'
    assert gui_ctx.viewer.show_drawn.call_args.args == ('bgr',)
    assert gui_ctx.scope_display_thread.named_hold == ('the composite', 4.0)
    assert _held_for(gui_ctx, clock, seconds=4) == (True, False)


def test_a_composite_run_that_merged_nothing_shows_nothing(gui_ctx, display, held):
    import concurrent.futures

    from _lumascope.modules.operation import Operation
    from _lumascope.modules.run_outcome import MergeReason, PendingRunOutcome, RunEnding
    from ui.composite_capture import show_merged_composite

    pending = PendingRunOutcome()
    token = pending.arm(RunEnding('aborted', 'stopped', 'The run was stopped.'))
    pending.resolve(token, artifact_path=None, merge_reason=MergeReason.MERGE_RAISED)
    run = Operation()
    concurrent.futures.Future.set_result(run, pending.wait(timeout_s=0))
    gui_ctx.scope_display = display

    show_merged_composite(run)

    assert ui_backlog() == 0, 'a run that merged nothing posted a held frame'


def test_enhances_preview_is_held_a_second_from_its_draw(gui_ctx, display, held, monkeypatch):
    import ui.post_processing as post_processing

    gui_ctx.scope_display = display
    clock = _hold_clock(monkeypatch)
    post_processing.QuickEnhanceControls._queue_derived_image(
        None, np.zeros((4, 4, 3), dtype=np.uint8), 8
    )
    assert not gui_ctx.scope_display_thread.protocol_hold_in_force
    held.run()
    assert gui_ctx.viewer.show_drawn.call_args.args == ('bgr',)
    assert gui_ctx.scope_display_thread.named_hold is None, (
        "Enhance's preview follows its own press"
    )
    assert _held_for(gui_ctx, clock) == (True, False)
