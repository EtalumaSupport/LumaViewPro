# Copyright Etaluma, Inc.
"""Every identity field a saved frame carries names the channel it was acquired on.

A saved image records WHAT was imaged. How that image is displayed -- the
per-layer false-color toggle, the per-step False_Color column -- is a separate
fact that must never reach a field describing the specimen.

The save seams used to carry two channel-valued arguments for one fact, and the
one that reached durable storage was the one nobody passed: it defaulted to
'BF', so every manual capture stamped itself brightfield regardless of the
channel its LED had just lit. Quick Enhance then read that back and declined to
false-color a green frame, because the file said brightfield. The filename beside
it named the fluorescence channel.

A second carrier hid underneath. Channel.Modality was derived from the render
color, which collapses to 'BF' whenever false color is off -- so one file could
carry Channel.Name = the LED 1 key and Channel.Modality = BF, disagreeing with itself,
with the second field tracking a checkbox.

These tests assert the invariant directly rather than the symptom: identity is
independent of rendering, at every seam and in every identity field.
"""

import ast
import inspect

import numpy as np
import pytest
import tifffile as tf

from _lumascope.modules import image_save, image_utils
from tests.frame_records import frame_record, plate, write_recorded
from tests.scope_fakes import bind_settings_like_a_session
from _lumascope.modules.channel_record import release_colors
from tests.stock_channels import LED1


LAYER = LED1
PLATE = '24 well microplate'


@pytest.fixture
def identity_scope(sim_scope):
    """A real Lumascope with the acquisition context generate_image_metadata reads.

    Production hands these seams a live Lumascope -- on a scope with no motor
    board, one composed with Null boards, never None. A None scope raises out of
    generate_image_metadata before a channel is ever written, so it cannot
    observe this invariant at all.
    """
    bind_settings_like_a_session(
        sim_scope,
        objective_id='20x Oly',
        protocol={'labware': PLATE},
        stage_offset={'x': 0.0, 'y': 0.0},
    )
    return sim_scope


def _read_identity(path) -> dict:
    """Every identity field on the file, from whichever container carries it.

    A 16-bit non-OME frame takes the ImageJ path, whose description holds the
    Channel block plus the Modality field; an 8-bit frame carries a JSON
    description with the same block and no Modality, which is ImageJ-only.
    Read as a third-party consumer (FIJI, MATLAB) would.
    """
    with tf.TiffFile(str(path)) as handle:
        photometric = int(handle.pages[0].photometric)
        imagej = handle.imagej_metadata
        if imagej and 'channel' in imagej:
            channel = ast.literal_eval(imagej['channel'])
            return {
                'Name': channel['Name'][0],
                'Modality': channel['Modality'][0],
                'mode': imagej.get('mode'),
                'photometric': photometric,
            }
        description = handle.shaped_metadata[0]
        return {
            'Name': description['Channel']['Name'][0],
            'Modality': None,
            'mode': None,
            'photometric': photometric,
            'plane': description.get('Plane', {}),
        }


def _read_channel(path) -> str:
    return _read_identity(path)['Name']


# ---------------------------------------------------------------------------
# T1 -- the invariant, driven through the real manual-capture entry point
# ---------------------------------------------------------------------------


def _run_manual_capture(tmp_path, scope, file_lane, *, false_color_active, use_crosshairs):
    """Drive the one manual-capture path with the real save underneath it.

    Deliberately does NOT patch save_image: the defect lives in what reaches
    the file, so a test that patches the save cannot see it. The layer under
    test is the open drawer; the settings are the shipped template with the
    capture written to this test's folder at 8 bits.
    """
    from _lumascope.modules.manual_capture import ManualCaptureController
    from tests.settings_fixtures import complete_settings

    settings = complete_settings(
        live_folder=str(tmp_path),
        separate_folder_per_channel=False,
        image_output_format={'live': 'TIFF', 'run': 'TIFF'},
        image_mode='8bit',
    )
    settings[LAYER].update(
        {
            'exposure_ms': 10,
            'frames_summed': 1,
            'illumination_ma': 100,
            'false_color': false_color_active,
        }
    )
    capture = ManualCaptureController(
        on_saved=lambda folder: None,
        scope=scope,
        settings_snapshot=lambda: settings,
        shown_channel=lambda: LAYER,
        engineering_mode=lambda: False,
        channel_colors=release_colors,
        file_lane=file_lane,
        files_still_writing=lambda before: None,
    )
    capture.start_save_still(bullseye=False, crosshairs=use_crosshairs).result(timeout=30)

    return sorted((tmp_path / 'Manual').glob('*.tiff'))


@pytest.mark.parametrize('false_color_active', [True, False], ids=['fc_on', 'fc_off'])
@pytest.mark.parametrize('use_crosshairs', [False, True], ids=['plain', 'crosshairs'])
def test_manual_capture_stamps_the_acquiring_layer(
    identity_scope, tmp_path, file_lane, false_color_active, use_crosshairs
):
    """A manual capture records the channel its LED lit, in all four
    combinations of the false-color toggle and the overlay.

    The toggle moves the photometric interpretation and never the name.
    """
    identity_scope.illumination.led_on(channel=LAYER, illumination_ma=100)

    written = _run_manual_capture(
        tmp_path,
        identity_scope,
        file_lane,
        false_color_active=false_color_active,
        use_crosshairs=use_crosshairs,
    )

    assert written, 'the manual capture wrote no file'
    for path in written:
        assert _read_channel(path) == LAYER, (
            f'{path.name} records {_read_channel(path)!r}, not the acquiring '
            f'channel {LAYER!r} -- the false-color toggle '
            f'({false_color_active}) must not decide what the file says it is'
        )
        # Filenames are built from the layer, never from the render color, so
        # this fix must leave every one of them byte-identical.
        assert LAYER in path.name, f'{path.name} lost the layer token'


def test_manual_capture_records_the_real_drive_current(identity_scope, tmp_path, file_lane):
    """Metadata looks up the LED current for the channel it is told. Asking for
    brightfield's current while a fluorescence LED was lit recorded 0 mA on
    every manual capture -- a zero that was never measured."""
    identity_scope.illumination.led_on(channel=LAYER, illumination_ma=100)

    written = _run_manual_capture(
        tmp_path, identity_scope, file_lane, false_color_active=False, use_crosshairs=False
    )

    illumination = _read_identity(written[0])['plane'].get('Illumination')
    assert illumination, (
        f"recorded illumination is {illumination!r}: asking for brightfield's "
        'current while the green LED was lit recorded a zero that was never '
        'measured'
    )


# ---------------------------------------------------------------------------
# T2 -- the two acquisition paths agree
# ---------------------------------------------------------------------------


def test_manual_and_protocol_captures_of_one_frame_agree(identity_scope, tmp_path):
    """The same frame, saved through the manual call shape and the protocol
    call shape, must carry the same channel. This is the test that would have
    caught both halves of the defect as one."""
    array = np.zeros((8, 8), dtype=np.uint8)

    manual = image_save.save_image(
        identity_scope,
        array.copy(),
        save_folder=str(tmp_path),
        file_root='manual_',
        append='a',
        tail_id_mode=None,
        channel=LAYER,
        false_color_on=False,
        output_format='TIFF',
        save_encoding='8bit',
        significant_bits=8,
        objective_id=identity_scope.runtime_state.get_current_objective_id(),
        frame_record=frame_record(),
        labware=plate(),
        well_label=None,
        channel_colors=release_colors(),
        white_bits=None,
        fallback_focus=None,
    )
    protocol = image_save.save_image(
        identity_scope,
        array.copy(),
        save_folder=str(tmp_path),
        file_root='protocol_',
        append='b',
        tail_id_mode=None,
        channel=LAYER,
        false_color_on=True,
        output_format='TIFF',
        save_encoding='8bit',
        significant_bits=8,
        objective_id=identity_scope.runtime_state.get_current_objective_id(),
        frame_record=frame_record(),
        labware=plate(),
        well_label=None,
        channel_colors=release_colors(),
        white_bits=None,
        fallback_focus=None,
    )

    assert _read_channel(manual) == _read_channel(protocol) == LAYER, (
        f'manual says {_read_channel(manual)!r}, protocol says '
        f'{_read_channel(protocol)!r} -- one frame, one channel'
    )


# ---------------------------------------------------------------------------
# T3 -- the contract that keeps the default from creeping back
# ---------------------------------------------------------------------------


SEAMS = [
    image_save.prepare_image_for_saving,
    image_save.save_image,
]


@pytest.mark.parametrize('func', SEAMS, ids=lambda f: f.__qualname__)
def test_save_seams_require_a_channel(func):
    """A save that never states its channel must be unconstructible -- the
    guard is the absence of a default, not a reminder at each call site."""
    params = inspect.signature(func).parameters

    assert 'channel' in params, f'{func.__qualname__} must take a channel'
    param = params['channel']
    assert param.default is inspect.Parameter.empty, (
        f'{func.__qualname__} must require channel, not default it -- a '
        'defaulted channel silently asserts brightfield'
    )
    assert param.kind is inspect.Parameter.KEYWORD_ONLY, (
        f'{func.__qualname__}.channel must be keyword-only so no positional '
        'call can bind it by accident'
    )


@pytest.mark.parametrize('func', SEAMS, ids=lambda f: f.__qualname__)
def test_save_seams_no_longer_carry_two_channel_arguments(func):
    """Deleting the positional `color` slot is what makes the rename safe: a
    stale positional call would otherwise rebind silently to the next
    parameter."""
    params = inspect.signature(func).parameters
    for retired in ('color', 'true_color'):
        assert retired not in params, (
            f'{func.__qualname__} still takes {retired!r} -- two channel-valued '
            'arguments for one fact is the defect itself'
        )


def test_save_image_rejects_a_missing_channel(identity_scope):
    with pytest.raises(TypeError, match='channel'):
        image_save.save_image(
            identity_scope,
            np.zeros((4, 4), dtype=np.uint8),
            save_encoding='8bit',
            significant_bits=8,
            false_color_on=False,
            objective_id=identity_scope.runtime_state.get_current_objective_id(),
            frame_record=frame_record(),
            labware=plate(),
            well_label=None,
            channel_colors=release_colors(),
            white_bits=None,
            fallback_focus=None,
        )


def test_metadata_rejects_a_channel_outside_the_vocabulary(identity_scope):
    """The seam is a public surface once channel is required; an index or a
    typo must not reach durable metadata as an identity."""
    with pytest.raises(ValueError, match='unknown channel'):
        image_save.generate_image_metadata(
            identity_scope,
            channel=3,
            plate_x_mm=0,
            plate_y_mm=0,
            stage_z_um=0,
            objective_id=identity_scope.runtime_state.get_current_objective_id(),
            frame_record=frame_record(),
            labware=plate(),
            well_label=None,
            fallback_focus=None,
        )


# ---------------------------------------------------------------------------
# T4 -- the composite exports
# ---------------------------------------------------------------------------


def test_composite_export_stamps_composite(identity_scope, tmp_path):
    """A multi-channel composite is what it is: Composite, an established
    vocabulary word the derived-output writers already emit."""
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    path = image_save.save_image(
        identity_scope,
        rgb,
        save_folder=str(tmp_path),
        file_root='composite_',
        append='A1',
        tail_id_mode='increment',
        channel='Composite',
        false_color_on=False,
        output_format='TIFF',
        save_encoding='8bit',
        significant_bits=8,
        objective_id=identity_scope.runtime_state.get_current_objective_id(),
        frame_record=frame_record(),
        labware=plate(),
        well_label=None,
        channel_colors=release_colors(),
        white_bits=None,
        fallback_focus=None,
    )
    assert _read_identity(path)['Name'] == 'Composite', (
        'a multi-channel composite must record Composite, not brightfield'
    )


def test_single_channel_composite_export_stamps_that_channel(identity_scope, tmp_path):
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    path = image_save.save_image(
        identity_scope,
        rgb,
        save_folder=str(tmp_path),
        file_root=f'{LAYER}_Image_',
        append='A1',
        tail_id_mode='increment',
        channel=LAYER,
        false_color_on=False,
        output_format='TIFF',
        save_encoding='8bit',
        significant_bits=8,
        objective_id=identity_scope.runtime_state.get_current_objective_id(),
        frame_record=frame_record(),
        labware=plate(),
        well_label=None,
        channel_colors=release_colors(),
        white_bits=None,
        fallback_focus=None,
    )
    assert _read_identity(path)['Name'] == LAYER, (
        'a single-channel composite export records the channel it holds'
    )


# ---------------------------------------------------------------------------
# T5 -- rendering must not rewrite a recorded identity
# ---------------------------------------------------------------------------


def test_false_colour_off_does_not_rewrite_recorded_identity(identity_scope, tmp_path):
    """Both identity fields agree with each other and with the acquiring
    channel, whichever way the toggle is set -- while the rendering fields do
    differ, so the test cannot be satisfied by disabling false color outright.

    Pre-fix the toggle-off file carried Channel.Name = the LED 1 key with
    Channel.Modality = BF: two identity fields in one file, disagreeing, the
    second tracking a checkbox.
    """
    array = np.zeros((8, 8), dtype=np.uint16)

    def _save(false_color_on, root):
        return image_save.save_image(
            identity_scope,
            array.copy(),
            save_folder=str(tmp_path),
            file_root=root,
            append='x',
            tail_id_mode=None,
            channel=LAYER,
            false_color_on=false_color_on,
            output_format='TIFF',
            save_encoding='right_aligned',
            significant_bits=12,
            objective_id=identity_scope.runtime_state.get_current_objective_id(),
            frame_record=frame_record(),
            labware=plate(),
            well_label=None,
            channel_colors=release_colors(),
            white_bits=None,
            fallback_focus=None,
        )

    on = _read_identity(_save(True, 'on_'))
    off = _read_identity(_save(False, 'off_'))

    assert on['Name'] == off['Name'] == LAYER, (
        f'Channel.Name differs with the toggle: {on["Name"]!r} vs {off["Name"]!r}'
    )
    assert on['Modality'] == off['Modality'] == 'MIF', (
        f'Channel.Modality differs with the toggle: {on["Modality"]!r} vs '
        f'{off["Modality"]!r} -- it must describe the specimen, not the display'
    )
    assert on['mode'] != off['mode'], (
        f'the toggle must still change how the file is rendered (mode was '
        f'{on["mode"]!r} both ways), or this test passes vacuously by having '
        'disabled false color altogether'
    )


# ---------------------------------------------------------------------------
# T6 -- a recorded frame states its channel whatever the toggle
# ---------------------------------------------------------------------------


def test_video_frame_render_colour_cannot_reach_an_identity_field(sim_scope, tmp_path):
    """A recorded frame is named for its channel whatever the false-color
    toggle: the toggle colours how the frame is shown, and the file states
    the same channel, display name and modality with it on or off."""
    stated = {}
    for false_color_on in (False, True):
        path = tmp_path / f'frame_{false_color_on}.tiff'
        write_recorded(
            sim_scope,
            np.full((8, 8), 200, dtype=np.uint16),
            path,
            channel=LED1,
            false_color_on=false_color_on,
            save_encoding='right_aligned',
        )
        written = image_utils.read_file_record(path)
        stated[false_color_on] = (written['channel'], written.get('channel_display'))

    assert stated[True] == stated[False]
    assert stated[True][0] == LED1
