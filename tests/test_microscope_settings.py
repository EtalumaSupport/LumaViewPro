# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression tests for microscope settings load / save.

Added for issue #616: no-camera startup corrupted stored exposures.

Root cause: the Lumascope camera cache defaulted `max_exposure` to 0.0 and
only populated it during `_populate_camera_cache()`, which early-returns
when no camera is connected. `MicroscopeSettings.load_settings()` used the
cached value as an exposure-slider upper bound, hitting an `if exp <=
max_exposure` branch where `max_exposure == 0` caused every stored
exposure to be clamped to 0. Shutdown's `save_settings()` then wrote
zeros back to disk, corrupting the settings file for future sessions.

Structural fix (4.1): the camera's limits (`capabilities.camera_limits`)
are `None` (not 0.0) when no camera is connected, so callers can
distinguish "camera missing" from a real driver value. The exposure slider's
maximum is the session's answer (`ScopeSession.channel_sliders`, pinned in
tests/test_the_slider_spans_are_the_sessions.py), None with no camera, which
the slider leaves alone.
"""

from unittest.mock import MagicMock

import pytest

from _lumascope.modules.scope_capabilities import FrameSize


class TestCoalescingApplier:
    """Issue #624: rapid set_frame_size calls on Pylon must NOT queue
    up behind each other (each takes ~11s due to stop/start grabbing),
    or the UI appears frozen for minutes. _CoalescingApplier keeps at
    most one task in flight; new submissions during an apply collapse
    into the latest value."""

    def _make(self):
        # kivy isn't importable in the test env, but _CoalescingApplier
        # is pure Python -- import it directly without dragging in the
        # MicroscopeSettings class (which imports Kivy).
        import pathlib

        src = pathlib.Path(__file__).parent.parent / 'ui' / 'microscope_settings.py'
        # Load only the helper by reading the source and exec'ing the
        # class block. Heavier but avoids Kivy / Clock imports at
        # module load.
        text = src.read_text()
        # Carve out the _CoalescingApplier class by string slicing
        # between its marker and the next class.
        start = text.index('class _CoalescingApplier:')
        end = text.index('class MicroscopeSettings')
        snippet = (
            'import logging, threading\n'
            'from _lumascope.modules.notification_center import notifications\n'
            'logger = logging.getLogger(__name__)\n' + text[start:end]
        )
        ns = {}
        exec(compile(snippet, str(src), 'exec'), ns)
        return ns['_CoalescingApplier']()

    def test_single_submit_applies_once(self):
        applier = self._make()
        fn = MagicMock()
        assert applier.submit((1900, 2100)) is True
        applier.apply_pending(fn)
        fn.assert_called_once_with((1900, 2100))

    def test_submit_returns_false_when_in_flight(self):
        applier = self._make()
        assert applier.submit(('a',)) is True  # first queues
        assert applier.submit(('b',)) is False  # second coalesces
        # Apply picks up the LATEST only.
        fn = MagicMock()
        applier.apply_pending(fn)
        fn.assert_called_once_with(('b',))

    def test_late_arrival_picked_up_same_task(self):
        applier = self._make()
        applier.submit((1900, 2100))

        calls = []

        def _fn(val):
            calls.append(val)
            if len(calls) == 1:
                # Simulate UI submitting a fresh value while the first
                # apply is mid-execution.
                applier.submit((3860, 2100))

        applier.apply_pending(_fn)
        assert calls == [(1900, 2100), (3860, 2100)]

    def test_exception_clears_in_flight(self):
        # The failure is raised to the caller, which reports it; the gate is
        # open again by then, so the next edit is not wedged behind it.
        applier = self._make()
        applier.submit((1900, 2100))

        def _fn(val):
            raise RuntimeError('pylon sulked')

        with pytest.raises(RuntimeError, match='pylon sulked'):
            applier.apply_pending(_fn)
        # Next submit should succeed as a fresh enqueue.
        assert applier.submit((1900, 2100)) is True

    def test_later_failures_are_logged_not_dropped(self, monkeypatch):
        # The first failure is raised and shown; each later one in the same
        # drain is reported log-only, so none of them vanishes unrecorded.
        from _lumascope.modules.notification_center import notifications

        reported = []
        monkeypatch.setattr(
            notifications, 'report_outcome', lambda e, **kw: reported.append((e, kw))
        )
        applier = self._make()
        applier.submit(('first',))

        def _fn(val):
            if val == ('first',):
                applier.submit(('second',))
            raise RuntimeError(f'refused {val[0]}')

        with pytest.raises(RuntimeError, match='refused first'):
            applier.apply_pending(_fn)
        assert [(str(e), kw['log_only']) for e, kw in reported] == [('refused second', True)]

    def test_empty_pending_is_noop(self):
        applier = self._make()
        # Never submitted -- apply should short-circuit.
        fn = MagicMock()
        applier.apply_pending(fn)
        fn.assert_not_called()

    def test_distinct_value_still_applies(self):
        """A new pair submitted after a drain (resolution edit,
        binning-driven halving) is enqueued and applied."""
        applier = self._make()
        calls = []
        applier.submit((1900, 1900))
        applier.apply_pending(calls.append)
        assert applier.submit((1896, 1896)) is True
        applier.apply_pending(calls.append)
        assert calls == [(1900, 1900), (1896, 1896)]


# ---------------------------------------------------------------------------
# The handlers read the widget and hand the value to the Session member on
# the camera lane (submit_reported); the Session applies and stores. The
# redraws that run after the camera answers show the store: the selectors,
# the frame boxes, the display mode, the FOV. MicroscopeSettings imports
# Kivy, so each method is AST-extracted and exec'd with a controlled
# namespace (the test_layer_control_ag_exposure_floor pattern) and bound to
# a SimpleNamespace self.
# ---------------------------------------------------------------------------


def _ms_source_tree():
    """The module's AST, read once so every extractor below shares one read."""
    import ast
    import pathlib

    src = pathlib.Path(__file__).parent.parent / 'ui' / 'microscope_settings.py'
    return ast.parse(src.read_text())


def _extract_ms_constant(name: str):
    """A module-level constant, taken from the source the methods come from.

    Hand-copying it into the test would let the two drift apart in silence,
    which is the whole failure this extraction harness exists to avoid.
    """
    import ast

    for node in _ms_source_tree().body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f'microscope_settings.{name} not found')


def _extract_ms_method(method_name: str) -> str:
    import ast

    tree = _ms_source_tree()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'MicroscopeSettings':
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == method_name:
                    return ast.unparse(child)
    raise AssertionError(f'MicroscopeSettings.{method_name} not found')


def _bind_write_frame_text(fake_self):
    """Give a fake panel the REAL frame-box write funnel.

    Stubbing it would hide the focus guard from every test that writes these
    boxes, and the guard is the only reason the funnel exists.
    """
    fn = _compile_ms_method('_write_frame_text', {})
    return lambda width, height: fn(fake_self, width, height)


def _compile_ms_method(method_name: str, namespace: dict):
    from ui.ui_helpers import show_on_slider, typed_number

    fn_src = _extract_ms_method(method_name)
    # The module's own helpers the methods call.
    ns = {
        'show_on_slider': show_on_slider,
        'typed_number': typed_number,
        **namespace,
    }
    exec(compile(fn_src, f'<microscope_settings::{method_name}>', 'exec'), ns)
    return ns[method_name]


class _RecordingGuiLogger:
    """Records the GUI log calls a redraw makes, in order."""

    def __init__(self, ids=None):
        self.calls = []
        self._ids = ids or {}

    def frame_size(self, width, height, binning_size):
        self.calls.append(('frame_size', width, height, binning_size))


class TestTheFramingRedrawShowsTheStore:
    """_framing_applied (the redraw after the camera answers a binning pick
    or a frame edit) shows what the Session stored: the delivered frame in
    the boxes, the stored binning in the selector. The field of view follows
    the optics event (test_the_field_of_view_label_follows_the_optics.py)."""

    def _make(self, settings, spinner_text):
        from types import SimpleNamespace

        ids = {
            'binning_spinner': SimpleNamespace(text=spinner_text),
            'frame_width_id': SimpleNamespace(text='', focus=False),
            'frame_height_id': SimpleNamespace(text='', focus=False),
        }
        log = _RecordingGuiLogger(ids)
        namespace = {'_app_ctx': SimpleNamespace(ctx=SimpleNamespace(settings=settings))}
        namespace['gui_logger'] = log
        applied = _compile_ms_method('_framing_applied', namespace)
        redraw = _compile_ms_method('_redraw_framing', namespace)
        fake_self = SimpleNamespace(
            ids=ids,
            _refresh_binning_depth_hint=lambda: None,
            _ui_binning_size=lambda: int(settings['binning']['size'].split('x')[0]),
        )
        fake_self._write_frame_text = _bind_write_frame_text(fake_self)
        fake_self._redraw_framing = lambda: redraw(fake_self)
        return (lambda: applied(fake_self)), ids, log

    def test_the_redraw_writes_the_boxes_from_the_delivered_frame(self):
        # The delivered geometry differs from any request (quantized
        # delivery); the Session stored IT, and the redraw shows it.
        settings = {'frame': {'width': 1896, 'height': 1900}, 'binning': {'size': '1x1'}}
        applied, ids, log = self._make(settings, '1x1')

        applied()

        assert ids['frame_width_id'].text == '1896'
        assert ids['frame_height_id'].text == '1900'
        assert log.calls == [('frame_size', 1896, 1900, 1)], (
            'the framing the camera answered with is recorded once'
        )

    def test_a_refused_pick_puts_the_selector_back(self):
        # The Session refused the pick and stored nothing, so the selector
        # goes back to the stored factor and the boxes to the stored frame.
        settings = {'frame': {'width': 960, 'height': 600}, 'binning': {'size': '2x2'}}
        applied, ids, _log = self._make(settings, '8x8')

        applied()

        assert ids['binning_spinner'].text == '2x2'
        assert ids['frame_width_id'].text == '960'
        assert ids['frame_height_id'].text == '600'

    def _refresh_fov(self, monkeypatch, fov):
        """Run the refresh against a scope whose field of view is ``fov``
        (the refusal that says why when it cannot say one); returns the two
        label texts."""
        from types import SimpleNamespace

        import _lumascope.modules.app_context as app_context
        import _lumascope.modules.common_utils as common_utils_real

        # a stand-in by design: the widget's subject is the display of the
        # scope's answer, which the scope's own test pins on the simulator
        ctx = SimpleNamespace(
            scope=SimpleNamespace(
                runtime_state=SimpleNamespace(optics_status=SimpleNamespace(field_of_view=fov))
            )
        )
        monkeypatch.setattr(app_context, 'ctx', ctx)
        fn = _compile_ms_method(
            'refresh_fov_labels',
            {'_app_ctx': SimpleNamespace(ctx=ctx), 'common_utils': common_utils_real},
        )
        ids = {
            'field_of_view_width_id': SimpleNamespace(text='stale'),
            'field_of_view_height_id': SimpleNamespace(text='stale'),
        }
        fn(SimpleNamespace(ids=ids))
        return ids['field_of_view_width_id'].text, ids['field_of_view_height_id'].text

    def test_the_readout_shows_the_scopes_field_of_view(self, monkeypatch):
        from _lumascope.modules.scope_capabilities import FieldOfView

        fov = FieldOfView(width_um=714.6, height_um=716.2)
        assert self._refresh_fov(monkeypatch, fov) == ('715.0', '716.0')

    def test_a_field_of_view_the_scope_cannot_say_reads_unknown(self, monkeypatch):
        # No objective, no camera report, no optics: the readout says so
        # rather than keep a stale value or compute one from a guess.
        from _lumascope.modules.exceptions import PixelSizeUnknownError

        unknown = PixelSizeUnknownError('binning_unread')
        assert self._refresh_fov(monkeypatch, unknown) == ('unknown', 'unknown')


class TestSelectBinningHandler:
    """select_binning_size reads the selector and hands the pick to the
    camera API (``scope.camera``) on the camera lane; the store is the
    camera API's to write. During init it only redraws. Live, it shows the
    frame the new binning will give in the boxes before it submits, so an
    edit typed while the apply runs is read against the binning the selector
    shows. A preview the camera API refuses is reported once, through the
    real boundary, and no apply is sent."""

    @pytest.fixture(autouse=True)
    def _reported(self, monkeypatch):
        """The outcomes the real boundary hands the one reporter, in order."""
        from _lumascope.modules.notification_center import notifications

        reported = []
        monkeypatch.setattr(
            notifications, 'report_outcome', lambda exc, **_kw: reported.append(exc)
        )
        return reported

    def _make_select(self, initializing, settings, preview_refusal=None):
        from types import SimpleNamespace

        import _lumascope.modules.binning as binning_real
        from _lumascope.modules.gui_request import refused_in_this_input, run_reported

        submits = []
        previews = []
        applies = []

        def _frame_at_binning(size):
            previews.append(size)
            if preview_refusal is not None:
                raise preview_refusal
            return FrameSize(960, 600)

        # A stand-in by design: the subject is the handler's answer to what
        # the camera API says; its own refusal is pinned against the
        # simulated scope in
        # test_an_argument_a_member_cannot_use_is_refused_before_it_is_read.py.
        scope = SimpleNamespace(
            camera=SimpleNamespace(
                frame_at_binning=_frame_at_binning,
                set_binning=lambda size: applies.append(size),
            )
        )
        ctx = SimpleNamespace(
            settings=settings,
            initializing=initializing,
            scope=scope,
            camera_executor=object(),
        )
        ids = {
            'binning_spinner': SimpleNamespace(text='2x2'),
            'frame_width_id': SimpleNamespace(text='1920', focus=False),
            'frame_height_id': SimpleNamespace(text='1200', focus=False),
        }

        def _submit_reported(call, redraw, label, *, lane=None):
            submits.append(
                {
                    'call': call,
                    'redraw': redraw,
                    'label': label,
                    'lane': lane,
                    'boxes': (ids['frame_width_id'].text, ids['frame_height_id'].text),
                    'stored_binning': settings['binning']['size'],
                }
            )

        namespace = {
            '_app_ctx': SimpleNamespace(ctx=ctx),
            'binning': binning_real,
            'gui_logger': MagicMock(),
            'logger': MagicMock(),
            'submit_reported': _submit_reported,
            'run_reported': run_reported,
            'refused_in_this_input': refused_in_this_input,
        }
        fn = _compile_ms_method('select_binning_size', namespace)
        redraw = _compile_ms_method('_redraw_framing', namespace)
        fake_self = SimpleNamespace(
            ids=ids,
            _refresh_binning_depth_hint=lambda: None,
            _framing_applied=lambda: None,
        )
        fake_self._write_frame_text = _bind_write_frame_text(fake_self)
        fake_self._redraw_framing = lambda: redraw(fake_self)
        return fn, fake_self, ctx, submits, previews, applies

    def test_initializing_only_redraws_and_submits_nothing(self):
        # Bring-up applies the stored binning and frame; the selector is only
        # being set from the store, so no camera work is enqueued.
        settings = {'binning': {'size': '2x2'}, 'frame': {'width': 960, 'height': 600}}
        fn, fake_self, _ctx, submits, previews, applies = self._make_select(True, settings)

        fn(fake_self)

        assert submits == [], 'during init no camera work is enqueued'
        assert previews == [] and applies == []
        assert fake_self.ids['frame_width_id'].text == '960'  # the stored frame
        assert fake_self.ids['frame_height_id'].text == '600'

    def test_live_select_previews_the_frame_before_the_submit(self):
        settings = {'binning': {'size': '1x1'}, 'frame': {'width': 1920, 'height': 1200}}
        fn, fake_self, ctx, submits, previews, applies = self._make_select(False, settings)

        fn(fake_self)

        assert previews == [2]
        assert len(submits) == 1
        submit = submits[0]
        assert submit['boxes'] == ('960', '600'), (
            'the boxes must show the frame the new binning gives BEFORE the submit'
        )
        assert submit['stored_binning'] == '1x1', "the store is the camera API's to write"
        assert submit['label'] == 'BINNING'
        assert submit['lane'] is ctx.camera_executor
        assert submit['redraw'] is fake_self._framing_applied
        submit['call']()
        assert applies == [2]

    def test_a_refused_preview_is_reported_once_and_sends_no_apply(self, _reported, monkeypatch):
        from _lumascope.modules.exceptions import CameraSettingUnsupportedError

        # The GUI's input: the pick, its refused preview and the apply it skips are one.
        monkeypatch.setattr('_lumascope.modules.gui_request._input_frame', lambda: 41)

        settings = {'binning': {'size': '1x1'}, 'frame': {'width': 1920, 'height': 1200}}
        refusal = CameraSettingUnsupportedError('binning', 2, [1], message='not offered')
        fn, fake_self, _ctx, submits, previews, applies = self._make_select(
            False, settings, preview_refusal=refusal
        )

        fn(fake_self)

        assert previews == [2]
        assert _reported == [refusal], 'the refusal reaches the one reporter, once'
        assert submits == [] and applies == [], 'an apply the Session would refuse is not sent'
        assert fake_self.ids['binning_spinner'].text == '1x1', (
            'the selector shows the stored binning'
        )
        assert (fake_self.ids['frame_width_id'].text, fake_self.ids['frame_height_id'].text) == (
            '1920',
            '1200',
        )


class TestImageModeMirrorAgreesWithTheStore:
    """The display mirror never disagrees with the stored mode.

    Config is assembled from the store, while the on-screen depth hints read
    the mirror; capture_depth rides the mode into saved output, so the two
    answering differently would change the file without changing the screen.
    Agreement holds because the one writer of the mirror, the image-mode
    redraw that runs after the camera answers, writes it from the stored
    mode, and the mirror's untouched default is the same mode the resolver
    reports for a store that has never been written.
    """

    def _make_redraw(self, stored_mode, shown_mode):
        from types import SimpleNamespace

        import _lumascope.modules.image_mode as image_mode_real
        from ui.microscope_settings import IMAGE_MODE_LABELS

        settings = {'image_mode': stored_mode}
        scope_display = SimpleNamespace(image_mode=shown_mode)
        ids = {
            'image_mode_spinner': SimpleNamespace(text=IMAGE_MODE_LABELS[shown_mode]),
        }
        log = _RecordingGuiLogger(ids)
        ctx = SimpleNamespace(settings=settings, scope_display=scope_display)
        fn = _compile_ms_method(
            '_redraw_image_mode',
            {
                '_app_ctx': SimpleNamespace(ctx=ctx),
                'image_mode': image_mode_real,
                'IMAGE_MODE_LABELS': IMAGE_MODE_LABELS,
                'gui_logger': log,
            },
        )
        fake_self = SimpleNamespace(
            ids=ids,
            _refresh_binning_depth_hint=lambda: None,
            _refresh_jpg_depth_hint=lambda: None,
        )
        return (lambda: fn(fake_self)), settings, scope_display, ids, log

    def test_the_untouched_mirror_matches_a_prepared_store(self):
        # Before any selection the mirror carries its property default and
        # the store carries the template's mode, which every prepared dict
        # has. Both must name the same mode, or the GUI and a headless
        # caller would start out disagreeing.
        import _lumascope.modules.image_mode as image_mode_real
        from tests.settings_fixtures import complete_settings

        assert complete_settings()['image_mode'] == image_mode_real.DEFAULT_IMAGE_MODE

    def test_the_redraw_leaves_the_mirror_and_the_store_in_agreement(self):
        # The redraw runs whatever the outcome: after an accepted change the
        # store moved and the mirror has not yet; after a refusal the store
        # stayed and the selector moved. Either way the mirror follows the
        # store.
        import _lumascope.modules.image_mode as image_mode_real
        from ui.microscope_settings import IMAGE_MODE_LABELS

        for stored in image_mode_real._MODE_TABLE:
            redraw, settings, scope_display, ids, _log = self._make_redraw(
                stored, shown_mode='12bit_scaled' if stored != '12bit_scaled' else '8bit'
            )

            redraw()

            assert settings['image_mode'] == scope_display.image_mode, (
                f'the redraw to {stored} left the mirror and the store disagreeing'
            )
            assert ids['image_mode_spinner'].text == IMAGE_MODE_LABELS[stored]

    def test_a_refused_format_puts_the_selector_back(self):
        # The Session refused 12-bit and stored nothing; the selector the
        # person moved goes back to the stored mode.
        from ui.microscope_settings import IMAGE_MODE_LABELS

        redraw, _settings, scope_display, ids, _log = self._make_redraw(
            '8bit', shown_mode='12bit_scientific'
        )
        scope_display.image_mode = '8bit'

        redraw()

        assert ids['image_mode_spinner'].text == IMAGE_MODE_LABELS['8bit']
        assert scope_display.image_mode == '8bit'


class TestTheFrameBoxesRecordWhatWasTyped:
    """A frame edit reports what the user entered, before anything acts on it.

    The boxes are an editor: until an apply lands they can hold a size no
    camera is at. Two things follow, and both are pinned here. The typed value
    is recorded FIRST, so a bundle reads in the order the user acted and a
    freeze cannot swallow the entry. And an entry that is not a pair of
    integers is a CORRECTION, not a request -- emptying a box used to log
    FRAME_SIZE for the size already in force, so the record claimed an edit
    that never happened while the box sat blank.
    """

    def _make(self, width_text, camera_present=True):
        from types import SimpleNamespace

        records = []
        # The record and the apply in the one order they happened.
        settings = {'frame': {'width': 768, 'height': 1200}}
        boxes = {
            'frame_width_id': SimpleNamespace(text=width_text, focus=False),
            'frame_height_id': SimpleNamespace(text='1200', focus=False),
        }

        def _typed():
            return {
                'width': boxes['frame_width_id'].text,
                'height': boxes['frame_height_id'].text,
            }

        applied = []

        def _set_frame_size(width, height):
            applied.append({'width': width, 'height': height})
            return {'width': width, 'height': height} if camera_present else None

        ctx = SimpleNamespace(
            settings=settings,
            scope=SimpleNamespace(camera=SimpleNamespace(set_frame_size=_set_frame_size)),
            camera_executor=object(),
        )

        def _submit_reported(call, redraw, label, *, lane=None):
            # The camera lane, run inline: the apply is what is under test.
            call()

        fn = _compile_ms_method(
            'frame_size',
            {
                '_app_ctx': SimpleNamespace(ctx=ctx),
                'logger': MagicMock(),
                '_FRAME_BOXES': _extract_ms_constant('_FRAME_BOXES'),
                'gui_logger': SimpleNamespace(
                    text_input=lambda name, value: records.append((name, str(value)))
                ),
                'submit_reported': _submit_reported,
            },
        )
        fake_self = SimpleNamespace(
            ids=boxes,
            _typed_frame_dimensions=_typed,
            _frame_size_applier=TestCoalescingApplier()._make(),
            _framing_applied=lambda: None,
        )
        fake_self._write_frame_text = _bind_write_frame_text(fake_self)
        return fn, fake_self, records, applied, settings, boxes

    def test_the_committed_box_names_itself(self):
        fn, fake_self, records, _applied, _settings, boxes = self._make('800')
        boxes['frame_height_id'].text = '640'

        fn(fake_self, 'frame_height_id')

        assert records[0] == ('FRAME_HEIGHT', '640'), (
            f'the height box reported under the wrong name: {records}'
        )

    def test_a_blank_entry_is_reported_as_a_correction_and_applies_nothing(self):
        fn, fake_self, records, applied, _settings, _boxes = self._make('')

        fn(fake_self, 'frame_width_id')

        assert ('FRAME_WIDTH', '') in records, (
            f'the blank entry itself was never recorded: {records}'
        )
        assert ('FRAME_WIDTH_APPLIED', '768') in records, (
            f'the correction was not reported under _APPLIED: {records}'
        )
        assert applied == [], (
            'an unparseable entry must not be applied -- substituting the '
            f'stored size reports a framing the user never asked for: {applied}'
        )

    def test_a_blank_entry_puts_both_boxes_back(self):
        fn, fake_self, _records, _applied, settings, boxes = self._make('')

        fn(fake_self, 'frame_width_id')

        assert boxes['frame_width_id'].text == str(settings['frame']['width'])
        assert boxes['frame_height_id'].text == str(settings['frame']['height'])

    def test_a_disconnected_camera_still_records_the_entry(self):
        """The user typed it whether or not a camera was there to hear it.

        That an absent camera stores nothing is the camera API's answer, pinned
        in tests/test_the_session_applies_and_stores_camera_settings.py.
        """
        fn, fake_self, records, _applied, _settings, _boxes = self._make(
            '800', camera_present=False
        )

        fn(fake_self, 'frame_width_id')

        assert ('FRAME_WIDTH', '800') in records, (
            f'a frame edit with no camera left no trace at all: {records}'
        )


class TestTheImageModeSelectorRendersTheApi:
    """The selector offers what the API offers, and the JPG hint is the API's
    predicate; the panel decides neither."""

    def test_every_mode_is_offered(self):
        """The selector lists every mode the API offers, in its order, by label."""
        from types import SimpleNamespace

        import _lumascope.modules.image_mode as image_mode_real
        from ui.microscope_settings import IMAGE_MODE_LABELS

        spinner = SimpleNamespace(values=None)
        fn = _compile_ms_method(
            'load_image_modes',
            {'image_mode': image_mode_real, 'IMAGE_MODE_LABELS': IMAGE_MODE_LABELS},
        )
        fn(SimpleNamespace(ids={'image_mode_spinner': spinner}))
        assert spinner.values == [
            '8-bit',
            'Scientific (full depth)',
            'Scaled (full depth)',
            'RGB (full depth)',
        ]

    def test_every_label_names_one_mode(self):
        """Every mode has a label and the label maps back to that mode, so a
        pick reaches the API as the mode the selector showed."""
        from _lumascope.modules.image_mode import ImageMode
        from ui.microscope_settings import IMAGE_MODE_LABELS, LABEL_TO_IMAGE_MODE

        assert set(IMAGE_MODE_LABELS) == set(ImageMode)
        for mode, label in IMAGE_MODE_LABELS.items():
            assert LABEL_TO_IMAGE_MODE[label] == mode

    def test_every_output_format_has_one_label_and_reads_back_from_it(self):
        """The sequenced selector offers every format, and each label reads
        back to its format, so a pick stores the format the selector showed."""
        from _lumascope.modules.image_mode import OutputFormat
        from ui.setting_controls import MICROSCOPE_SETTINGS

        (row,) = [r for r in MICROSCOPE_SETTINGS if r.path == 'image_output_format.run']
        assert set(row.choices) == set(OutputFormat)
        assert [row.value_of(row.label(fmt)) for fmt in row.choices] == list(row.choices)

    def test_the_mode_labels_differ_in_their_first_word(self):
        """A spinner shortens text too wide for it from the right, so labels that
        share their opening read the same in the closed selector; each mode's
        label is told apart by its first word."""
        from ui.microscope_settings import IMAGE_MODE_LABELS

        first_words = [label.split()[0] for label in IMAGE_MODE_LABELS.values()]
        assert len(set(first_words)) == len(first_words), first_words

    def test_the_jpg_hint_shows_the_sessions_read(self, sim_session):
        from types import SimpleNamespace

        from _lumascope.modules import gui_logger
        from _lumascope.modules.image_mode import ImageMode

        fn = _compile_ms_method(
            '_refresh_jpg_depth_hint',
            {
                '_app_ctx': SimpleNamespace(ctx=SimpleNamespace(session=sim_session)),
                'gui_logger': gui_logger,
            },
        )
        sim_session.set_setting('image_output_format.live', 'JPG')
        shown = []
        for mode in (ImageMode.SCIENTIFIC, ImageMode.EIGHT_BIT):
            sim_session.scope.camera.set_image_mode(mode)
            panel = SimpleNamespace(jpg_depth_hint_active=None)
            fn(panel)
            shown.append(panel.jpg_depth_hint_active)

        assert shown == [True, False]


def test_the_jpg_quality_row_follows_the_stored_formats(sim_session):
    """The JPG quality row stands while either stored format, live or run, is
    JPG, whatever the selectors show: a selector reading JPG over a stored
    TIFF does not raise it."""
    from types import SimpleNamespace

    from _lumascope.modules.image_mode import OutputFormat

    fn = _compile_ms_method(
        '_show_jpg_quality_row',
        {
            '_app_ctx': SimpleNamespace(ctx=SimpleNamespace(session=sim_session)),
            'OutputFormat': OutputFormat,
        },
    )
    shown = {}
    for live, run in (('TIFF', 'TIFF'), ('JPG', 'TIFF'), ('TIFF', 'JPG')):
        sim_session.set_setting('image_output_format.live', live)
        sim_session.set_setting('image_output_format.run', run)
        panel = SimpleNamespace(
            jpg_quality_shown=None,
            ids={
                'live_image_output_format_spinner': SimpleNamespace(text='JPG'),
                'sequenced_image_output_format_spinner': SimpleNamespace(text='JPG'),
            },
        )
        fn(panel)
        shown[(live, run)] = panel.jpg_quality_shown

    assert shown == {('TIFF', 'TIFF'): False, ('JPG', 'TIFF'): True, ('TIFF', 'JPG'): True}


def test_a_stored_format_redraws_the_jpg_hint(monkeypatch):
    """The JPG hint follows the stored formats, whoever wrote them: a format's
    change routes to the capture redraw, which asks the API's predicate again."""
    from types import SimpleNamespace

    import ui.listener_bridge as listener_bridge
    from ui.microscope_settings import MicroscopeSettings

    refreshed = []

    class _Capture(MicroscopeSettings):
        def __init__(self):
            # a stand-in by design: Kivy is stubbed in the test process; the subject is the redraw
            self.ids = {
                'jpg_quality_slider': SimpleNamespace(value=None),
                'jpg_quality_value_label': SimpleNamespace(text=''),
                'enable_scale_bar_btn': SimpleNamespace(state=''),
            }

        def show_controls(self):
            pass

        def _show_jpg_quality_row(self):
            pass

        def _refresh_jpg_depth_hint(self):
            refreshed.append(True)

    panel = _Capture()
    settings = {'jpg_quality': 90, 'scale_bar': {'enabled': False}, 'show_tooltips': True}
    ctx = SimpleNamespace(
        settings=settings, motion_settings=SimpleNamespace(ids={'microscope_settings_id': panel})
    )
    import _lumascope.modules.app_context as _app_ctx

    monkeypatch.setattr(_app_ctx, 'ctx', ctx)
    for path in ('image_output_format.live', 'image_output_format.run'):
        for redraw, _channel in listener_bridge._routed(path):
            redraw(ctx, path)
    assert refreshed == [True, True]


def test_a_mode_redraw_refreshes_the_jpg_hint():
    """The JPG hint follows the mode as well as the format: a redraw of the
    stored mode asks the API's predicate again."""
    from types import SimpleNamespace

    import _lumascope.modules.image_mode as image_mode_real
    from ui.microscope_settings import IMAGE_MODE_LABELS

    settings = {'image_mode': '12bit_scientific'}
    ids = {'image_mode_spinner': SimpleNamespace(text=IMAGE_MODE_LABELS['12bit_scientific'])}
    refreshed = []
    fn = _compile_ms_method(
        '_redraw_image_mode',
        {
            '_app_ctx': SimpleNamespace(
                ctx=SimpleNamespace(
                    settings=settings, scope_display=SimpleNamespace(image_mode=None)
                )
            ),
            'image_mode': image_mode_real,
            'IMAGE_MODE_LABELS': IMAGE_MODE_LABELS,
            'gui_logger': _RecordingGuiLogger(ids),
        },
    )
    fn(
        SimpleNamespace(
            ids=ids,
            _refresh_binning_depth_hint=lambda: None,
            _refresh_jpg_depth_hint=lambda: refreshed.append(True),
        )
    )
    assert refreshed == [True]
