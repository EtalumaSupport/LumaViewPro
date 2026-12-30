"""A saved frame reaches the display through the run's ``frame_captured`` event.

After every saved protocol frame the GUI holds that frame on screen for a
moment, so the user sees what was saved before the live preview overwrites
it. The writer used to find the display by reading the GUI's application
context from inside the engine; then it called a hold hook the GUI handed in
by name. Now the run publishes ``frame_captured`` with a ``FrameCaptured`` (image,
frames_summed, frame_significant_bits, channel) once the frame's write is the batch's, and every GUI
run starter subscribes its window's hold, which hands the frame to the
display to render on its own thread and keep for a moment. The engine names no display. The dead ``update_scope_display``
field, which nothing read, stays gone.
"""

import ast
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.protocol_drives import lent_run_claim
from tests.frame_records import frame_record, plate
from _lumascope.modules.protocol_image_writer import RunWriteBatch
from _lumascope.modules.image_mode import ImageCaptureConfig
from _lumascope.modules.protocol_image_writer import ProtocolImageWriter
from _lumascope.modules.run_events import FrameCaptured, RunEvents
from tests.ast_seams import gui_modules, parse_module, production_modules
from tests.stock_channels import LED0
from tests.scope_fakes import spec_scope

# ui.ui_helpers imports Kivy's clock and a widget; conftest mocks ``kivy`` but
# not its submodules, so the two it needs are stubbed the way the other GUI
# module tests stub theirs.
for _name in ('kivy.clock', 'kivy.uix', 'kivy.uix.scrollview'):
    sys.modules.setdefault(_name, MagicMock())


from _lumascope.modules.run_outcome import EndingLatch
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.lumascope_api.frame_record import CapturedStill
from tests.protocol_drives import a_frame_sizing


def _writer(events):
    writer = ProtocolImageWriter(
        scope=spec_scope(),
        events=events,
        aborted=threading.Event(),
        write_batch=RunWriteBatch(MagicMock()),
        abort_fn=lambda: None,
        end_run_fatally=lambda ending: None,
        fatal_abort_event=threading.Event(),
        ending=EndingLatch(),
        execution_record=None,
        leds_off_fn=lambda: None,
        is_run_in_progress_fn=lambda: True,
        image_capture_config=ImageCaptureConfig.from_image_mode('8bit'),
        timestamp_overlay=True,
        video_max_fps=0,
        video_sizing_fps=None,
        frame_sizing=a_frame_sizing(),
        engineering_mode=False,
        run_claim=lent_run_claim(),
        labware=plate(),
        to_plate=None,
        captures_asked=1,
        channel_colors=release_colors(),
    )
    scope = writer._scope
    # The objective the frame is taken with, read at capture.
    scope.runtime_state.resolve_current_objective.return_value = ('4x Oly', {})
    scope.capabilities.has_turret = False
    scope.led_connected = False
    # Read-only, as capture_still returns every image.
    captured = np.zeros((4, 4), dtype=np.uint8)
    captured.flags.writeable = False
    # A run's capture always measures the frame's saturation.
    scope.imaging.capture_still.return_value = CapturedStill(
        image=captured, record=frame_record(saturated_fraction=0.0)
    )
    scope.imaging.last_capture_info = {}
    return writer


def _capture_one_still(writer, channel='BF'):
    protocol = MagicMock()
    protocol.file_name_prefix = ''
    writer.capture(
        scan_count=0,
        curr_step=0,
        save_folder='/tmp',
        step={
            'Name': 'stepA',
            'Label': '',
            'Acquire': 'image',
            'Auto_Gain': False,
            'channel': channel,
            'Gain': 2.0,
            'Exposure': 10.0,
            'Objective': '4x',
            'Well': 'A1',
            'Z-Slice': 0,
            'Tile': '',
            'Illumination': 50.0,
            'False_Color': False,
        },
        output_format='TIFF',
        protocol=protocol,
        enable_image_saving=True,
    )


@pytest.fixture
def no_context(monkeypatch):
    import _lumascope.modules.app_context as _app_ctx

    monkeypatch.setattr(_app_ctx, 'ctx', None)


class TestFrameCapturedCarriesTheSavedFrame:
    def test_a_saved_frame_reaches_the_event_with_no_context_in_the_process(self, no_context):
        """The writer hands the frame, its sum count, its depth and the
        step's channel to the event, after the frame's write was submitted,
        with nothing in the process for it to read a display from."""
        seen = []
        writer = _writer(None)

        def _captured(captured):
            seen.append(
                (
                    captured.image,
                    captured.frames_summed,
                    captured.frame_significant_bits,
                    captured.channel,
                    writer._write_batch._executor.put.called,
                )
            )

        writer._events = RunEvents(frame_captured=_captured)

        _capture_one_still(writer, channel=LED0)

        assert len(seen) == 1, seen
        image, frames_summed, bits, channel, submitted = seen[0]
        assert image.shape == (4, 4)
        assert (frames_summed, bits, channel) == (1, 8, LED0)
        assert submitted, 'frame_captured must follow the write being handed to the batch'

    def test_the_handler_holds_the_captures_own_read_only_frame(self, no_context):
        """The handler holds the array the file is written from: the
        capture's own image, read-only (capture_still makes every image
        it returns read-only), never a writeable copy a handler could
        change."""
        seen = []
        writer = _writer(RunEvents(frame_captured=lambda captured: seen.append(captured.image)))

        _capture_one_still(writer)

        (image,) = seen
        assert image is writer._scope.imaging.capture_still.return_value.image
        with pytest.raises(ValueError):
            image[0, 0] = 1

    def test_no_handler_no_event_and_no_error(self, no_context):
        """A headless run subscribes nothing; the writer saves and moves on."""
        writer = _writer(RunEvents())

        _capture_one_still(writer)

        assert writer._write_batch._executor.put.called, 'the save itself must still run'

    def test_a_failed_handler_is_reported_once_as_itself_and_the_save_goes_on(
        self, no_context, monkeypatch
    ):
        """A frame the handler cannot show -- here one deeper than its declared
        depth -- is reported once, unasked, as the exception it is, under the
        event's name, and the capture's write is still submitted."""
        from _lumascope.modules.exceptions import FrameDepthError
        from _lumascope.modules.notification_center import notifications

        reported = []
        monkeypatch.setattr(notifications, 'report_outcome', lambda e, **k: reported.append((e, k)))
        failure = FrameDepthError(4095, 8)

        def _captured(_captured):
            raise failure

        writer = _writer(RunEvents(frame_captured=_captured))

        _capture_one_still(writer)

        assert writer._write_batch._executor.put.called, 'the save itself must still run'
        assert reported == [(failure, {'solicited': False, 'category': 'frame_captured'})], reported


class TestTheGuiHandlerLooksTheDisplayUpLate:
    def test_a_missing_display_is_reported_by_the_delivery(self, monkeypatch):
        """A run that starts before the display is built: the handler's late
        read fails inside the event's delivery, which reports it once,
        unasked, and the save goes on."""
        import _lumascope.modules.app_context as _app_ctx

        from _lumascope.modules.notification_center import notifications
        from ui.ui_helpers import show_captured_frame

        monkeypatch.setattr(_app_ctx, 'ctx', SimpleNamespace())
        reported = []
        monkeypatch.setattr(notifications, 'report_outcome', lambda e, **k: reported.append((e, k)))
        writer = _writer(RunEvents(frame_captured=show_captured_frame))

        _capture_one_still(writer)

        holds = [(e, k) for e, k in reported if isinstance(e, AttributeError)]
        assert len(holds) == 1, reported
        assert holds[0][1]['solicited'] is False
        assert writer._write_batch._executor.put.called, 'the save itself must still run'

    def test_the_handler_reaches_the_live_display(self, monkeypatch):
        import _lumascope.modules.app_context as _app_ctx

        from ui.ui_helpers import show_captured_frame

        display = MagicMock()
        monkeypatch.setattr(_app_ctx, 'ctx', SimpleNamespace(scope_display=display))
        image = np.full((2, 2), 200, dtype=np.uint8)

        show_captured_frame(FrameCaptured(image, 1, 8, 8, LED0))

        ((held, frames_summed, bits, white), kw) = display.hold_protocol_saved_image.call_args
        assert held is image, 'the frame is handed over as saved, unrendered'
        assert (frames_summed, bits, white) == (1, 8, 8)
        assert kw['held'].channel == LED0, 'the frame is drawn in its own channel colour'


# Each window's hold for a frame: the handler a still's events subscribe, and a run's.
# The Qt window's run hold is made for its live view, so it is a call.
_HOLDS = {
    'ui': {'still': 'show_captured_still', 'run': 'show_captured_frame'},
    'qt': {'still': '_hold_still', 'run': 'hold_brief()'},
}


def _the_handler(call: ast.Call) -> str | None:
    """What a ``RunEvents(...)`` call subscribes as its ``frame_captured``.

    A function's name, a method's own name, or for a handler made at the
    call, its maker's name with ``()``.
    """
    for kw in call.keywords:
        if kw.arg == 'frame_captured':
            made = isinstance(kw.value, ast.Call)
            handler = kw.value.func if made else kw.value
            name = handler.attr if isinstance(handler, ast.Attribute) else ast.unparse(handler)
            return f'{name}()' if made else name
    return None


def _given_to_a_still(call: ast.Call, parents: dict) -> bool:
    """Whether ``call`` is written as the ``events`` of a ``start_save_still(...)``."""
    keyword = parents.get(call)
    starter = parents.get(keyword)
    return (
        isinstance(keyword, ast.keyword)
        and keyword.arg == 'events'
        and isinstance(starter, ast.Call)
        and isinstance(starter.func, ast.Attribute)
        and starter.func.attr == 'start_save_still'
    )


class TestEveryGuiRunStarterSubscribesTheHandler:
    def test_every_run_events_the_gui_builds_subscribes_its_starters_hold(self):
        """Source-level: a GUI start without its hold would silently show
        nothing, and a run given the still's would hold every frame for the
        user's still time. Every ``RunEvents(...)`` a window builds subscribes
        that window's still hold when written as a still's ``events``, and
        its run hold everywhere else (``_HOLDS``)."""
        built = []
        offenders = []
        for rel, tree in gui_modules():
            window = 'qt' if rel.startswith(('qt/', 'lumaviewpro_qt')) else 'ui'
            parents = {
                child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
            }
            for n in ast.walk(tree):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id == 'RunEvents'
                ):
                    kind = 'still' if _given_to_a_still(n, parents) else 'run'
                    built.append((window, kind, f'{rel}:{n.lineno}'))
                    wanted = _HOLDS[window][kind]
                    if _the_handler(n) != wanted:
                        offenders.append(f'{rel}:{n.lineno} wants frame_captured={wanted}')
        kinds = {(window, kind) for window, kind, _where in built}
        assert kinds == {(window, kind) for window, holds in _HOLDS.items() for kind in holds}, (
            f'the guard would be vacuous for a kind: {built}'
        )
        assert not offenders, offenders

    def test_the_dead_display_key_is_gone_everywhere(self):
        """``update_scope_display`` was a field nothing read and three no-op
        lambdas feeding it; none of the four may come back, as a name, an
        attribute, a dict key or a keyword."""

        def _names_it(tree) -> bool:
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and n.id == 'update_scope_display':
                    return True
                if isinstance(n, ast.Attribute) and n.attr == 'update_scope_display':
                    return True
                if isinstance(n, ast.Constant) and n.value == 'update_scope_display':
                    return True
                if isinstance(n, ast.keyword) and n.arg == 'update_scope_display':
                    return True
            return False

        hits = [rel for rel, tree in production_modules() if _names_it(tree)]
        assert not hits, f'update_scope_display survives in {hits}'

    def test_the_writer_reads_no_context(self):
        """Structural: the display hold was the writer's last context read."""
        tree = parse_module('src/_lumascope/modules/protocol_image_writer.py')
        offenders = [
            node.lineno
            for node in ast.walk(tree)
            if (
                isinstance(node, ast.Import)
                and any(a.name == '_lumascope.modules.app_context' for a in node.names)
            )
            or (
                isinstance(node, ast.ImportFrom)
                and (
                    node.module == '_lumascope.modules.app_context'
                    or (
                        node.module == '_lumascope.modules'
                        and any(a.name == 'app_context' for a in node.names)
                    )
                )
            )
        ]
        assert not offenders, (
            f'src/_lumascope/modules/protocol_image_writer.py imports the application context at {offenders}'
        )


class TestTheEventCarriesASumWithItsCount:
    def test_a_sum_reaches_the_event_with_its_count_and_frame_depth(self):
        """A display renders a sum against one frame's white, so the event
        carries the sum as captured, how many frames it holds and their depth."""
        seen = []
        writer = _writer(RunEvents(frame_captured=seen.append))
        writer._scope.imaging.capture_still.return_value = CapturedStill(
            image=np.full((4, 4), 255, dtype=np.uint16),
            record=frame_record(frames_summed=3, frame_significant_bits=8, saturated_fraction=0.0),
        )

        _capture_one_still(writer)

        (captured,) = seen
        assert captured.image.dtype == np.uint16 and int(captured.image.min()) == 255
        assert (captured.frames_summed, captured.frame_significant_bits) == (3, 8)
