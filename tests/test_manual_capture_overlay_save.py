"""Regression: a manual capture saves what the operator can actually see.

The overlaid copy of a manual capture used to be written only when the app was
built in engineering mode, but the crosshairs toggle that produces the overlay
is available to everyone -- it is gated on a protocol being in progress, not on
a build mode. So an operator could switch crosshairs on, watch them render over
the live image, press capture, and receive a file with no overlay in it and no
message saying anything had been dropped.

The mode check also stood in front of the question that actually matters --
"is an overlay switched on?" -- which the very next line already asked, so the
two arms of the capture held the same fifteen-argument save call twice over.

Removing the mode check exposed a second defect underneath it. The overlay arm
grabbed its own frame rather than going through the plain capture, and that
grab was passing no frame count, so switching an overlay on silently reduced a
summed capture to a single frame and stamped the file at the unsummed depth.
Only the luminescence layer offers a summing control today, which is the sole
reason this had not been noticed.
"""

import ast
import pathlib
import types
from unittest.mock import patch

import numpy as np
import pytest

from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.lumascope_api._constants import AxisPosition, TurretStatus
from _lumascope.modules.axes import AxisState
from tests.ast_seams import parse_module
from _lumascope.modules.lumascope_api.frame_record import CapturedStill
from tests.frame_records import frame_record, plate
from tests.scope_fakes import spec_scope
from _lumascope.modules.channel_record import release_colors

LAYER = 'Lumi'


@pytest.fixture
def capture_ctx(tmp_path, file_lane):
    """A scope that answers what a manual capture reads, with no overlay set.

    Individual tests switch the overlays on and set the engineering mode. The
    layer carries no LED current, which keeps the dark-frame guard out of the
    way -- it is not what these tests are about. The camera lane runs the
    camera stage on the calling thread, as it does for a scope with no
    executors; the files are written on a real FILE lane.
    """
    scope = spec_scope()
    # The objective the frame is taken with, read at capture.
    scope.runtime_state.resolve_current_objective.return_value = ('4x Oly', {})
    scope.illumination.led_states = {}
    # The stage is over A1 of a 96-well plate: the file's well is named from
    # the position it records.
    a1 = plate('96 well microplate')
    scope.runtime_state.get_labware.return_value = a1
    a1_x_mm, a1_y_mm = a1.well_position(0, 0)
    scope.runtime_state.plate_transform.return_value = lambda x_um, y_um: PlateLocation(
        x_mm=a1_x_mm, y_mm=a1_y_mm, z_um=None
    )
    scope.motion.axis_positions = {
        'X': AxisPosition(AxisState.IDLE, 1000.0),
        'Y': AxisPosition(AxisState.IDLE, 2000.0),
    }
    record = frame_record()
    scope.imaging.capture_holding_channel_on_lane.return_value = CapturedStill(
        image=np.zeros((4, 4), dtype=np.uint8), record=record
    )
    scope.imaging.submit_still.side_effect = _run_on_the_calling_thread
    return types.SimpleNamespace(
        scope=scope,
        file_lane=file_lane,
        tmp_path=tmp_path,
        engineering_mode=False,
        use_bullseye=False,
        use_crosshairs=False,
    )


def _run_on_the_calling_thread(impl, name, *, args=(), waiter, ended, **bound):
    # The camera stage settles its waiter before this returns; the caller's
    # outcome is the still's end, unbounded here, settled by the FILE lane.
    try:
        waiter.set_result(impl(*args))
    except Exception as exc:
        waiter.set_exception(exc)
    return ended


def _run_capture(ctx, sum_count=1):
    """Drive the one manual-capture path and hand back its save calls."""
    from _lumascope.modules.manual_capture import ManualCaptureController
    from tests.settings_fixtures import complete_settings

    settings = complete_settings(
        live_folder=str(ctx.tmp_path), separate_folder_per_channel=False, image_mode='8bit'
    )
    settings[LAYER].update({'exposure_ms': 100, 'frames_summed': sum_count, 'illumination_ma': 0})
    capture = ManualCaptureController(
        on_saved=lambda folder: None,
        scope=ctx.scope,
        settings_snapshot=lambda: settings,
        shown_channel=lambda: LAYER,
        engineering_mode=lambda: ctx.engineering_mode,
        channel_colors=release_colors,
        file_lane=ctx.file_lane,
        files_still_writing=lambda before: None,
    )

    def _saved(scope, array, *, file_root, append, **kwargs):
        return pathlib.Path(ctx.tmp_path) / f'{file_root}{append}.tiff'

    with patch('_lumascope.modules.manual_capture.save_image', side_effect=_saved) as save_one:
        capture.start_save_still(
            bullseye=ctx.use_bullseye,
            crosshairs=ctx.use_crosshairs,
        ).result(timeout=10)
    return save_one


class TestOverlayIsSavedRegardlessOfBuildMode:
    def test_crosshairs_on_writes_the_overlay_copy(self, capture_ctx):
        """The defect itself: the operator sees crosshairs, so a copy carrying
        them must reach disk even though this is not an engineering build."""
        capture_ctx.engineering_mode = False
        capture_ctx.use_crosshairs = True

        save_one = _run_capture(capture_ctx)

        appends = [call.kwargs['append'] for call in save_one.call_args_list]
        assert len(appends) == 2, f'expected the clean image and an overlay copy, got {appends}'
        assert appends[1].endswith('_overlay')
        assert not appends[0].endswith('_overlay')

    def test_no_overlay_still_takes_the_single_plain_save(self, capture_ctx):
        """The no-overlay case is one file, grabbed with the frame count."""
        capture_ctx.engineering_mode = False

        save_one = _run_capture(capture_ctx, sum_count=3)

        assert save_one.call_count == 1
        kwargs = capture_ctx.scope.imaging.capture_holding_channel_on_lane.call_args.kwargs
        assert kwargs['sum_count'] == 3

    def test_engineering_mode_no_longer_decides_what_is_written(self):
        """Structural: the mode gate cannot be reintroduced quietly.

        A behavioural test only covers the modes it is run in; this pins that
        no save call sits under a branch on the build mode. The capture may
        still READ the flag -- it names a manual capture's turret position
        under it -- but WHICH files get written follows from the overlays that are
        switched on, never from how the application was built. Walks the
        AST rather than the text, so a mention in a comment is not a failure
        and a branch cannot hide behind reformatting.
        """

        def _reads_the_mode(expr):
            # A plain attribute read, or the ``getattr(ctx, 'engineering_mode', ...)``
            # form the engine's own retired reads used.
            return any(
                (isinstance(n, ast.Attribute) and n.attr == 'engineering_mode')
                or (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id == 'getattr'
                    and len(n.args) >= 2
                    and isinstance(n.args[1], ast.Constant)
                    and n.args[1].value == 'engineering_mode'
                )
                for n in ast.walk(expr)
            )

        def _save_calls(nodes):
            for node in nodes:
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call):
                        func = inner.func
                        name = (
                            func.attr
                            if isinstance(func, ast.Attribute)
                            else getattr(func, 'id', None)
                        )
                        if name == 'save_image':
                            yield inner.lineno

        tree = parse_module('src/_lumascope/modules/manual_capture.py')
        offenders = []
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _reads_the_mode(node.test):
                offenders.extend(_save_calls(node.body + node.orelse))
            elif isinstance(node, ast.IfExp) and _reads_the_mode(node.test):
                offenders.extend(_save_calls([node.body, node.orelse]))
        assert not offenders, (
            f'src/_lumascope/modules/manual_capture.py chooses a save call on engineering_mode at '
            f'line(s) {offenders}. What a capture writes follows from which '
            'overlays are switched on, not from how the application was built.'
        )


class TestSummingSurvivesAnOverlay:
    def test_overlay_capture_keeps_the_configured_frame_count(self, capture_ctx):
        """Switching on a display overlay must not change the exposure."""
        capture_ctx.engineering_mode = False
        capture_ctx.use_crosshairs = True

        _run_capture(capture_ctx, sum_count=3)

        kwargs = capture_ctx.scope.imaging.capture_holding_channel_on_lane.call_args.kwargs
        assert kwargs['sum_count'] == 3, (
            'the overlay path grabbed its frame without the configured frame '
            'count, so an overlay silently reduced a summed capture to one frame'
        )


class TestEngineeringModeNamesTheTurretPosition:
    """An engineering-mode manual capture keeps its turret position in the
    filename, in the one spelling the filename reader recognises.

    The token used to be appended by the free save-path function as ``_T<n>``,
    read off the application context two hops below this capture. That
    spelling is one no reader parses and shares its prefix with the tile
    vocabulary, and on a protocol run it duplicated the writer's own
    token, now ``Slot<n>``. The capture now composes its name through the same renderer
    the writer uses, so a manual capture and a protocol step spell the
    position the same way.
    """

    def test_engineering_mode_writes_the_canonical_turret_token(self, capture_ctx):
        capture_ctx.engineering_mode = True
        capture_ctx.scope.motion.turret_status = TurretStatus(AxisState.IDLE, 2)

        save_one = _run_capture(capture_ctx)

        append = save_one.call_args_list[0].kwargs['append']
        assert append == 'A1_Lumi_Slot2', append

    def test_the_legacy_spelling_is_gone(self, capture_ctx):
        capture_ctx.engineering_mode = True
        capture_ctx.scope.motion.turret_status = TurretStatus(AxisState.IDLE, 2)
        capture_ctx.use_crosshairs = True

        save_one = _run_capture(capture_ctx)

        appends = [call.kwargs['append'] for call in save_one.call_args_list]
        assert appends, 'no save reached disk'
        for append in appends:
            assert '_T2' not in append and 'Turret' not in append, append
            assert append.count('Slot2') == 1, append

    def test_an_unknown_turret_position_adds_no_token(self, capture_ctx):
        """A scope that has not reported a turret position yet names the file
        exactly as production mode does; nothing is invented."""
        capture_ctx.engineering_mode = True
        capture_ctx.scope.motion.turret_status = TurretStatus(AxisState.UNKNOWN, None)

        save_one = _run_capture(capture_ctx)

        assert save_one.call_args_list[0].kwargs['append'] == 'A1_Lumi'

    def test_production_mode_names_no_turret_position(self, capture_ctx):
        """Behaviour preserved on both sides of the change."""
        capture_ctx.engineering_mode = False
        capture_ctx.scope.motion.turret_status = TurretStatus(AxisState.IDLE, 2)

        save_one = _run_capture(capture_ctx)

        assert save_one.call_args_list[0].kwargs['append'] == 'A1_Lumi'


class TestASumsOverlayIsDrawnAsItIsShown:
    def test_the_overlay_renders_a_sum_against_one_frames_white(self, capture_ctx):
        """Three 8-bit frames summed to 255 are one frame's white; the overlay
        is drawn on that rendering, so the pixel is white, not 255 of 1023."""
        capture_ctx.use_crosshairs = True
        record = frame_record(frames_summed=3, frame_significant_bits=8)
        capture_ctx.scope.imaging.capture_holding_channel_on_lane.return_value = CapturedStill(
            image=np.full((4, 4), 255, dtype=np.uint16), record=record
        )

        save_one = _run_capture(capture_ctx, sum_count=3)

        overlay = save_one.call_args_list[1].args[1]
        assert overlay.dtype == np.uint8
        assert int(overlay[0, 0].min()) == 255
        # The sum is saved stating one frame's white; the overlay, already the
        # 8-bit rendering, states none.
        assert save_one.call_args_list[0].kwargs['white_bits'] == 8
        assert save_one.call_args_list[1].kwargs['white_bits'] is None
