# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Image Settings panel sends each gesture to the Session and draws what the Session stored and told.

The panel is driven offscreen in a process of its own
(``qt/tests/illumination_drive.py``), over a simulated session in an
installation ``qt.testing`` built, so its settings and logs are that
installation's and nothing here imports the API.
"""

import json

import pytest

from qt.testing import make_installation

# One worker runs the file, so the module's one driven panel is built once a run, not once on
# every worker that draws one of its tests (`--dist loadgroup`, in the pytest addopts).
pytestmark = [pytest.mark.slow, pytest.mark.xdist_group('qt_illumination_panel')]


@pytest.fixture(scope='module')
def driven():
    """What each gesture did, and the errors log's error lines, from one driven panel."""
    installation = make_installation(prefix='lvp_qt_illumination_test_')
    result = installation.root / 'result.json'
    try:
        done = installation.run_drive(
            'illumination_drive', str(installation.root), str(result), timeout_s=300
        )
        assert done.returncode == 0, done.stderr[-4000:]
        errors = [
            line
            for line in installation.errors_log().splitlines()
            if '[ERROR]' in line or '[CRITICAL]' in line
        ]
        yield json.loads(result.read_text(encoding='utf-8')), errors
    finally:
        installation.remove()


def test_a_typed_gain_is_stored_and_shown(driven):
    results, _errors = driven
    assert results['first_gain_box'] == f'{results["first_gain_stored"]:g}'
    assert results['typed_gain_stored'] is True
    assert results['typed_gain_box'] == '3.5'


def test_a_gain_past_the_camera_is_set_at_its_limit_told_and_shown(driven):
    results, _errors = driven
    clamped = results['clamped_gain_stored']
    assert clamped < 1000
    assert results['clamped_gain_box'] == f'{clamped:g}'
    assert [each['reason'] for each in results['clamped_gain_told']] == ['value_clamped']


def test_a_refused_exposure_is_told_and_the_box_shows_the_stored_one_again(driven):
    results, _errors = driven
    assert results['refused_exposure_unchanged'] is True
    assert results['refused_exposure_box'] == f'{results["refused_exposure_stored"]:g}'
    assert [each['reason'] for each in results['refused_exposure_told']] == ['out_of_range']


def test_a_typed_fractional_video_duration_is_stored_as_typed(driven):
    results, _errors = driven
    assert results['typed_video_stored'] is True
    assert results['typed_video_box'] == '2.5'


def test_each_shown_slider_moves_over_the_sessions_span_and_step(driven):
    """A drag to the first, second and last position stores the floor, a step above it and the top.

    Exposure, video duration and Sum on the shown channel; the composite
    threshold where the channel has one.
    """
    results, _errors = driven
    assert {'exposure_ms', 'video_duration_s', 'frames_summed'} <= results['slider_drags'].keys()
    for field, landed in results['slider_drags'].items():
        assert [stored for _expected, stored in landed] == [
            expected for expected, _stored in landed
        ], field


def test_an_arrow_on_the_exposure_and_video_sliders_stores_the_sessions_nudge(driven):
    """SliderSpan.nudge reaches the window: one arrow from the floor stores the floor plus the
    session's nudge, where the nudge is coarser than the step (exposure 0.01 ms, a press 1 ms)."""
    results, _errors = driven
    presses = results['slider_presses']
    assert all(step < nudge for step, nudge, _expected, _stored in presses.values()), presses
    for field, (_step, _nudge, expected, stored) in presses.items():
        assert stored == expected, field


def test_the_illumination_slider_stores_where_it_was_moved(driven):
    results, _errors = driven
    assert results['dragged_illumination_target'] != results['dragged_illumination_before']
    assert results['dragged_illumination_stored'] is True
    assert results['dragged_illumination_box'] == f'{results["dragged_illumination_target"]:g}'


def test_an_arrow_on_the_clicked_illumination_slider_stores_one_step(driven):
    results, _errors = driven
    assert results['arrowed_illumination_target'] != results['dragged_illumination_target']
    assert results['arrowed_illumination_stored'] is True


def test_two_arrows_before_the_led_answers_step_twice_from_where_the_handle_was_put(driven):
    """A live row's handle is drawn from the store only once its last write has answered, as
    Kivy's: two arrows pressed while the LED's lane is still busy move the handle two steps,
    and both are stored, the handle never pulled back to the value before them."""
    results, _errors = driven
    assert results['arrows_before_the_answer'] == [2, True]


def test_the_led_button_lights_the_shown_channel_and_the_histogram_draws(driven):
    results, _errors = driven
    assert results['led_toggled'] is True
    assert results['led_button'] == {'checked': True, 'tooltip': 'Turn on channel LED'}
    assert results['histogram_drawn'] is True


def test_the_histogram_reads_no_frame_while_the_picture_is_frozen(driven):
    """Kivy's histogram skips while the live picture is frozen; its bars stay those it drew."""
    results, _errors = driven
    assert results['histogram_frozen_kept'] is True
    assert results['histogram_redrawn_after'] is True


def test_the_frames_numbers_and_the_score_switch_are_engineering_modes_alone(driven):
    results, _errors = driven
    assert results['numbers_outside_engineering_mode'] == [False, False]
    assert results['numbers_in_engineering_mode'] == [True, True]


def test_the_score_reads_off_until_its_switch_turns_the_setting_on(driven):
    results, _errors = driven
    off = results['numbers_score_off']
    assert off['switch'] is False
    assert [line.split(':')[0] for line in off['lines']] == ['Mean', 'StdDev', 'AF Score']
    assert float(off['lines'][0].split(':')[1]) > 0
    assert off['lines'][2] == 'AF Score: off'
    assert results['score_switched_on'] is True
    assert float(results['numbers_score_on'][2].split(':')[1]) > 0


def test_the_switch_shows_a_write_made_outside_the_window(driven):
    results, _errors = driven
    assert results['switch_follows_the_store'] is True


def test_the_numbers_freeze_with_the_picture(driven):
    results, _errors = driven
    assert results['numbers_frozen_kept'] is True
    assert results['numbers_move_once_let_go'] is True


def test_the_numbers_are_blank_while_the_scope_is_held(driven):
    results, _errors = driven
    assert results['numbers_while_held'] == [True, ['Mean:', 'StdDev:', 'AF Score:']]
    assert results['numbers_after_the_hold'] is True


def test_auto_gain_grays_gain_and_exposure_while_it_runs(driven):
    results, _errors = driven
    assert results['auto_gain_offered'] is results['camera_supports_auto_gain'] is True
    assert results['auto_gain_on_stored'] is True
    assert results['auto_gain_on_rows_enabled'] == [False, False]
    assert results['auto_gain_off_stored'] is True
    assert results['auto_gain_off_rows_enabled'] == [True, True]


def test_a_channel_drawer_shows_its_channel_and_opens_under_its_bar(driven):
    """Kivy's drawers: a fluorescence channel titled as its excitation, no key name shown; a press
    on a closed bar shows the channel, and its controls open under its bar."""
    results, _errors = driven
    assert all(bar['tooltip'] == '' for bar in results['channel_bars'])
    assert any(bar['title'].endswith(' Excitation') for bar in results['channel_bars'])
    assert results['shown_moved'] is True
    assert results['open_bar_after_move'].endswith(' Excitation')
    assert results['body_under_open_bar'] is True
    # False Color, the CBT row, Sum and Auto Gain/Exp are shown where the API offers the
    # channel each and only there: [shown, the API offers it], on the transmitted channel
    # first shown, then on fluorescence, which sums.
    assert results['false_color_first'] == [False, False]
    assert results['false_color_moved'] == [True, True]
    assert results['threshold_first'] == [False, False]
    assert results['threshold_moved'] == [True, True]
    assert results['sum_first'] == [False, False]
    assert results['sum_moved'] == [True, True]
    assert results['auto_gain_first'] == [True, True]
    assert results['auto_gain_moved'] == [True, True]
    assert (
        results['illumination_box_after_move'] == f'{results["illumination_stored_after_move"]:g}'
    )


def test_a_drawers_swatch_is_kivys_rounded_rectangle(driven):
    """Each drawer's swatch is a rounded rectangle, as Kivy's: its corners are clear and its middle
    is its colour, at the pixel ratio of an ordinary screen and of a Retina one."""
    results, _errors = driven
    swatches = [bar['swatch'] for bar in results['channel_bars']]
    assert swatches
    assert all(swatch == {'corner': [0, 0], 'middle': [255, 255]} for swatch in swatches)


def test_false_color_acquire_and_an_outside_write(driven):
    results, _errors = driven
    assert results['false_color_toggled'] is True
    assert results['acquire_video_stored'] is True
    assert results['outside_write_box'] == '7'


def test_save_focus_stores_the_live_z_go_to_focus_returns_to_it_and_auto_focus_is_stored(driven):
    """Save Focus stores the live Z as the shown channel's focus; Go to Focus, from elsewhere,
    moves Z back to it; the Auto Focus box stores the channel's autofocus as it is checked, and back."""
    results, _errors = driven
    focus = results['focus']
    assert focus['saved'] == pytest.approx(focus['saved_at'], abs=0.5)
    assert focus['away'] != pytest.approx(focus['saved_at'], abs=1)
    assert focus['back'] == pytest.approx(focus['saved_at'], abs=0.5)
    assert results['autofocus_box'] == {'flipped': True, 'restored': True}


def test_nothing_is_logged_as_an_error(driven):
    _results, errors = driven
    assert errors == []


def test_a_drawer_has_kivys_sections_in_kivys_order_with_kivys_words(driven):
    """Kivy's <ChannelControl>: its headings in order, their tooltips, each row's words."""
    results, _errors = driven
    assert results['headings'] == [
        ['Illumination', ''],
        ['Camera', ''],
        ['Focus', ''],
        ['Protocol Settings', ''],
        ['Video Settings', 'Define length of Protocol video at each Interval'],
        ['Acquire Settings', 'Choose channel activity for Protocol'],
        ['Display Properties', 'Histogram log display and false color channel images'],
    ]
    assert results['row_words'] == {
        'illumination_ma': ['LED (mA)', 'Adjust LED brightness'],
        'gain_db': ['Gain (dB)', 'Adjust camera gain setting'],
        'exposure_ms': ['Exp (ms)', 'Adjust camera exposure setting'],
        'frames_summed': ['Sum', ''],
        'video_duration_s': ['Duration (s)', 'Recording time for Protocol videos'],
        'composite_brightness_threshold_pct': [
            'CBT (%)',
            'Minimum Composite Brightness Threshold for Composite acquisition',
        ],
    }
    assert results['acquire_words'] == [
        ['None', 'Channel not used in Protocol or Manual Composite Acquisition'],
        ['Image', 'Acquire image in Protocol'],
        ['Video', 'Acquire video in Protocol'],
    ]
    assert results['display_words'] == [
        ['False Color', 'Apply false emission color to image'],
        ['Log', "Show the histogram's counts on a log scale"],
        ['AF Score', 'Show the focus score autofocus would give the live image'],
    ]


def test_a_typed_entry_is_recorded_as_kivys(driven):
    """An entry equal to the stored value writes and records nothing; Enter on no number puts the box
    back at once and records what was typed and what it was put back to."""
    results, _errors = driven
    channel = results['first_shown']
    assert results['retyped_records'] == []
    assert results['unread_box_at_once'] == '3.5'
    assert results['unread_records'] == [
        ['text_input', f'GAIN_{channel}', '-'],
        ['text_input', f'GAIN_{channel}_APPLIED', '3.5'],
    ]


def test_the_drawers_display_records_are_kivys(driven):
    """The capability sync line, the open channel, the settings drawn and the sum hint, under Kivy's names."""
    results, _errors = driven
    names = {name for kind, name, _value in results['records'] if kind == 'display'}
    channel = results['first_shown']
    assert 'CAMERA_CONTROLS' in names
    assert 'OPEN_CHANNEL' in names
    assert f'CHANNEL_PANEL_{channel}' in names
    assert f'SUM_DEPTH_HINT_{channel}' in names
    camera = next(v for k, n, v in results['records'] if n == 'CAMERA_CONTROLS')
    assert camera.startswith('camera=True led_board=True autogain=')


def test_to_all_steps_sets_every_step_of_the_channel_to_the_live_z(driven):
    """Kivy's To All Steps: the live Z written to every step of the shown channel in the open protocol,
    and the protocol's step table drawn again from it."""
    results, _errors = driven
    done = results['to_all_steps']
    assert done['tooltip'] == 'Set every protocol step in this channel to the current focus'
    assert done['step_z'] == pytest.approx(done['moved_to'], abs=0.5)
    assert float(done['table_z']) == pytest.approx(done['moved_to'], abs=0.5)
