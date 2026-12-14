# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The ratchet: a control added to the GUI cannot silently log nothing, and a
control cannot start writing another control's name.

Commit 3 of the gap-fill (``GUI_LOGGING_GAP_FILL_PLAN_2026-09-08.md``, D1).
Commits 1 and 2 filled thirteen silent controls and ten misattributed ones;
this is what stops the next one.

**The predicate is NAMING, not presence.** A census asking only "does this
control reach an emitter?" is exactly what passed all ten controls commit 2
had to fix -- each reached an emitter, and what came out named something else.
So the pin below is per-control: this control reaches THESE record names. A
handler rewired to a neighbour's emitter changes the pairing and fails here,
even though the unlogged set stays empty.

**Why the count could not be pinned before now.** Every census behind commits 1
and 2 read ``ui/lumaviewpro.kv`` alone, and Kivy also takes rules from
``Builder.load_string`` blocks in ``.py`` modules. D8 recorded one confirmed gap
in that blind spot. Sweeping it (this commit's first task) found the blind spot
held BOTH remaining unlogged controls and that the kv itself is clean -- which
is what makes a pinned number defensible at last.
``tests/gui_logging_census.py`` enumerates both sources so it cannot shrink back
to one file.

**What this does not assert.** A derived name (a layer's channel suffix, a jog
button's direction) is pinned by the HELPER that computes it, not by the string:
the value needs a running widget, and the suite mocks Kivy. Commit 2's pass
verified those derivations against the real parse tree; this guards the wiring
that reaches them.

Updating the pins is meant to be deliberate. A failure here is the question
"what record does this new control write, and does it name itself?" -- answer it
before editing the roster.
"""

from __future__ import annotations

import pytest

from tests.gui_logging_census import (
    LOAD_STRING_MODULES,
    census,
    handlers_run_twice_by_a_write,
    modules_holding_load_string,
    person_handlers_called_from_python,
    person_records_on_value_changes,
)


def _D(helper):
    """A record whose NAME this helper computes from the control's own
    identity -- a layer's channel suffix, a jog button's direction. The
    string needs a running widget, so what is pinned is the helper that
    builds it."""
    return f'via:{helper}'


# Controls that reach no gui_logger record at all. Each needs a reason; a new
# entry is a decision, not a formality.
_UNLOGGED = {
    # NOT a gap: dismissing a modal is not a control action. No close or
    # dismiss button anywhere in the app is censused, and the notification
    # popup's equivalent is carried by gui_logger.popup_response instead.
    'AdvancedSettings.Button(close)': 'excluded -- modal dismiss is not an action',
}
_ROSTER = {
    'AdvancedSettings.acceleration_pct_slider': ('ACCELERATION',),
    'AdvancedSettings.acceleration_pct_text': ('ACCELERATION', 'ACCELERATION_APPLIED'),
    'AdvancedSettings.high_conversion_gain': ('HIGH_CONVERSION_GAIN',),
    'AdvancedSettings.keep_led_between_steps_btn': ('KEEP_LED_BETWEEN_STEPS',),
    'AdvancedSettings.line_noise_reduction': ('LINE_NOISE_REDUCTION',),
    'AdvancedSettings.display_max_fps_slider': ('DISPLAY_MAX_FPS',),
    'AdvancedSettings.capture_shown_slider': ('CAPTURE_SHOWN_S',),
    'AdvancedSettings.firmware_update_btn': ('FIRMWARE_UPDATE',),
    'AdvancedSettings.firmware_withdraw_btn': ('FIRMWARE_WITHDRAW',),
    'AdvancedSettings.on_off_fan_spinner': ('ON_OFF_FAN',),
    'AdvancedSettings.protocol_led_on_btn': ('PROTOCOL_LED_ON',),
    'AdvancedSettings.pwm_fan_slider': ('PWM_FAN_PCT',),
    'AdvancedSettings.recording_max_fps_slider': ('RECORDING_MAX_FPS',),
    'AdvancedSettings.restore_after_home_id': ('RESTORE_AFTER_HOME',),
    'AdvancedSettings.scope_spinner': ('SCOPE',),
    'AdvancedSettings.separate_folder_per_channel_id': ('SEPARATE_FOLDERS',),
    'AdvancedSettings.show_step_locations_id': ('SHOW_STEP_LOCATIONS',),
    'AdvancedSettings.stimulation_settings_btn': ('STIMULATION_ENABLED',),
    'AdvancedSettings.tiling_overlap_spinner': ('TILING_OVERLAP',),
    'AdvancedSettings.video_max_duration_input': (
        'VIDEO_MAX_DURATION_S',
        'VIDEO_MAX_DURATION_S_APPLIED',
    ),
    'AdvancedSettings.video_timestamp_overlay_id': ('VIDEO_TIMESTAMP_OVERLAY',),
    'CellCountControls.FileChooseBTN(choose:load_cell_count_input_image)': (
        'FILE_CHOOSE',
        'FILE_CHOOSE_OPEN',
    ),
    'CellCountControls.FileChooseBTN(choose:load_cell_count_method)': (
        'FILE_CHOOSE',
        'FILE_CHOOSE_OPEN',
    ),
    'CellCountControls.FileSaveBTN(choose:saveas_cell_count_method)': (
        'FILE_SAVE',
        'FILE_SAVE_OPEN',
    ),
    'CellCountControls.FolderChooseBTN(choose:apply_cell_count_method_to_folder)': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    'CellCountControls.RoundedButton(apply_method_to_preview_image)': ('APPLY_METHOD_TO_PREVIEW',),
    'CellCountControls.cell_count_channel_spinner': ('CELL_COUNT_CHANNEL',),
    'CellCountControls.cell_count_fluorescent_mode_id': ('CELL_COUNT_FLUORESCENT_MODE',),
    'CellCountControls.slider_cell_count_area_id': ('CELL_COUNT_AREA_RANGE',),
    'CellCountControls.slider_cell_count_max_intensity_id': ('CELL_COUNT_MAX_INTENSITY_RANGE',),
    'CellCountControls.slider_cell_count_mean_intensity_id': ('CELL_COUNT_MEAN_INTENSITY_RANGE',),
    'CellCountControls.slider_cell_count_min_intensity_id': ('CELL_COUNT_MIN_INTENSITY_RANGE',),
    'CellCountControls.slider_cell_count_perimeter_id': ('CELL_COUNT_PERIMETER_RANGE',),
    'CellCountControls.slider_cell_count_sphericity_id': ('CELL_COUNT_SPHERICITY_RANGE',),
    'CellCountControls.slider_cell_count_threshold_id': ('CELL_COUNT_THRESHOLD',),
    'CellCountControls.text_cell_count_pixels_per_um_id': ('CELL_COUNT_PIXELS_PER_UM',),
    # The popup's title names whose Cancel it was.
    'CustomPopup.Button(cancel)': (_D('cancel'),),
    'CompositeGenControls.FolderChooseBTN(choose:apply_composite_gen_to_folder)': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    'GraphingControls.FileChooseBTN(choose:load_graphing_data)': (
        'FILE_CHOOSE',
        'FILE_CHOOSE_OPEN',
    ),
    'GraphingControls.FileSaveBTN(choose:save_graph)': (
        'FILE_SAVE',
        'FILE_SAVE_OPEN',
    ),
    'GraphingControls.graph_title_input': (_D('log_text_commit'),),
    'GraphingControls.graphing_x_axis_spinner': ('GRAPHING_X_AXIS',),
    'GraphingControls.graphing_y_axis_spinner': ('GRAPHING_Y_AXIS',),
    'GraphingControls.trendline_spinner': ('TRENDLINE',),
    'GraphingControls.x_axis_label_input': (_D('log_text_commit'),),
    'GraphingControls.y_axis_label_input': (_D('log_text_commit'),),
    'ImageSettings.toggle_imagesettings': ('IMAGE_SETTINGS_PANEL',),
    'ChannelControl.RoundedButton(apply_focus_to_channel_steps)': (
        _D('apply_focus_to_channel_steps'),
    ),
    'ChannelControl.RoundedButton(goto_focus)': (_D('goto_focus'),),
    'ChannelControl.RoundedButton(save_focus)': (_D('save_focus'),),
    'ChannelControl.acquire_image': (_D('update_acquire'),),
    'ChannelControl.acquire_none': (_D('update_acquire'),),
    'ChannelControl.acquire_video': (_D('update_acquire'),),
    'ChannelControl.auto_gain': (_D('update_auto_gain'),),
    'ChannelControl.autofocus': (_D('update_autofocus'),),
    'ChannelControl.composite_threshold_slider': (_D('composite_threshold_slider'),),
    'ChannelControl.composite_threshold_text': (_D('composite_threshold_text'),),
    'ChannelControl.enable_led_btn': (_D('led_toggle'),),
    'ChannelControl.exp_slider': (_D('exp_slider'),),
    'ChannelControl.exp_text': (_D('exp_text'),),
    'ChannelControl.false_color': (_D('false_color'),),
    'ChannelControl.gain_slider': (_D('gain_slider'),),
    'ChannelControl.gain_text': (_D('gain_text'),),
    'ChannelControl.ill_slider': (_D('ill_slider'),),
    'ChannelControl.ill_text': (_D('ill_text'),),
    'ChannelControl.logHistogram_id': (_D('log_histogram_scale'),),
    'ChannelControl.stim_disable_btn': (_D('update_stim_enable'),),
    'ChannelControl.stim_enable_btn': (_D('update_stim_enable'),),
    'ChannelControl.stim_freq_slider': (_D('stim_freq_slider'),),
    'ChannelControl.stim_freq_text': (_D('stim_freq_text'),),
    'ChannelControl.stim_ill_slider': (_D('stim_ill_slider'),),
    'ChannelControl.stim_ill_text': (_D('stim_ill_text'),),
    'ChannelControl.stim_pulse_count_slider': (_D('stim_pulse_count_slider'),),
    'ChannelControl.stim_pulse_count_text': (_D('stim_pulse_count_text'),),
    'ChannelControl.stim_pulse_width_slider': (_D('stim_pulse_width_slider'),),
    'ChannelControl.stim_pulse_width_text': (_D('stim_pulse_width_text'),),
    'ChannelControl.sum_slider': (_D('sum_slider'),),
    'ChannelControl.sum_text': (_D('sum_text'),),
    'ChannelControl.video_duration_slider': (_D('video_duration_slider'),),
    'ChannelControl.video_duration_text': (_D('video_duration_text'),),
    'MainDisplay.capture_btn': ('LIVE_CAPTURE',),
    'MainDisplay.composite_btn': ('COMPOSITE_CAPTURE',),
    'MainDisplay.fit_btn': ('FIT_IMAGE',),
    'MainDisplay.live_btn': ('CAM_PLAY',),
    'MainDisplay.live_folder_btn': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    'MainDisplay.one2one_btn': ('ONE_TO_ONE_IMAGE',),
    'MainDisplay.open_last_save_folder': ('OPEN_SAVE_FOLDER',),
    'MainDisplay.record_btn': ('RECORD',),
    'MainDisplay.stop_button_id': ('STOP',),
    'MainDisplay.take_back_control_btn': ('TAKE_BACK_CONTROL',),
    # The FRAME_SIZE record now comes from the redraw after the camera answers
    # (_framing_applied), passed as a callback the static census does not follow.
    'MicroscopeSettings.binning_spinner': ('BINNING',),
    'MicroscopeSettings.btn_advanced_settings': ('OPEN_ADVANCED_SETTINGS',),
    'MicroscopeSettings.btn_support_report': ('GENERATE_SUPPORT_REPORT',),
    'MicroscopeSettings.btn_zip_logs': ('ZIP_LOGS',),
    'MicroscopeSettings.enable_bullseye_btn_id': ('BULLSEYE',),
    'MicroscopeSettings.enable_crosshairs_btn': ('CROSSHAIRS',),
    'MicroscopeSettings.enable_live_image_histogram_equalization_btn': (
        'LIVE_HISTOGRAM_EQUALIZATION',
    ),
    'MicroscopeSettings.enable_scale_bar_btn': ('SCALE_BAR',),
    'MicroscopeSettings.frame_height_id': (_D('frame_size'),),
    'MicroscopeSettings.frame_width_id': (_D('frame_size'),),
    'MicroscopeSettings.image_mode_spinner': ('IMAGE_MODE',),
    'MicroscopeSettings.jpg_quality_slider': ('JPG_QUALITY',),
    'MicroscopeSettings.live_image_output_format_spinner': ('LIVE_IMAGE_OUTPUT_FORMAT',),
    'MicroscopeSettings.sequenced_image_output_format_spinner': ('SEQUENCED_IMAGE_OUTPUT_FORMAT',),
    'MicroscopeSettings.show_tooltips_btn': ('SHOW_TOOLTIPS',),
    'MicroscopeSettings.video_recording_format_spinner': ('VIDEO_RECORDING_FORMAT',),
    'MotionSettings.toggle_motionsettings': ('MOTION_SETTINGS_PANEL',),
    'PostProcessingAccordion.RoundedButton(open_cell_count)': ('OPEN_CELL_COUNT',),
    'PostProcessingAccordion.RoundedButton(open_graphing)': ('OPEN_GRAPHING',),
    'ProtocolSettings.FileChooseBTN(choose:load_protocol)': (
        'FILE_CHOOSE',
        'FILE_CHOOSE_OPEN',
    ),
    'ProtocolSettings.FileSaveBTN(choose:saveas_protocol)': (
        'FILE_SAVE',
        'FILE_SAVE_OPEN',
    ),
    # Its NEW record is written once the person agrees to replace an edited
    # protocol, by the build ask_before_replacing is handed, which the census
    # does not follow.
    'ProtocolSettings.RoundedButton(new_protocol)': ('NEW_PROTOCOL',),
    'ProtocolSettings.RoundedButton(save_protocol)': ('SAVE',),
    'ProtocolSettings.acquire_zstack_id': ('ACQUIRE_ZSTACK',),
    'ProtocolSettings.add_step_btn': ('INSERT_STEP',),
    'ProtocolSettings.capture_dur': ('PROTOCOL_DURATION',),
    'ProtocolSettings.capture_period': ('PROTOCOL_PERIOD',),
    'ProtocolSettings.capture_root': ('CAPTURE_ROOT',),
    'ProtocolSettings.change_step_btn': ('MODIFY_STEP',),
    'ProtocolSettings.delete_step_btn': ('DELETE_STEP',),
    'ProtocolSettings.labware_spinner': ('LABWARE',),
    'ProtocolSettings.next_step_btn': ('NEXT_STEP',),
    'ProtocolSettings.prev_step_btn': ('PREV_STEP',),
    'ProtocolSettings.protocol_disable_image_saving_id': ('PROTOCOL_DISABLE_IMAGE_SAVING',),
    'ProtocolSettings.protocol_zstacking_apply_id': ('APPLY_ZSTACKING',),
    'ProtocolSettings.run_autofocus_btn': (
        'ABORT_AF_SCAN',
        'AF_SCAN',
    ),
    'ProtocolSettings.run_protocol_btn': (
        'ABORT_PROTOCOL',
        'RUN',
    ),
    'ProtocolSettings.run_scan_btn': (
        'ABORT_SCAN',
        'SCAN',
    ),
    'ProtocolSettings.step_name_input': ('RENAME_STEP', 'STEP_NAME'),
    'ProtocolSettings.step_number_input': (
        'STEP_NUMBER',
        'STEP_NUMBER_APPLIED',
    ),
    'ProtocolSettings.tiling_size_apply_id': ('APPLY_TILING',),
    'ProtocolSettings.tiling_size_spinner': ('TILING',),
    'QuickEnhanceControls.FileChooseBTN(choose:load_quick_enhance_input_image)': (
        'FILE_CHOOSE',
        'FILE_CHOOSE_OPEN',
    ),
    'QuickEnhanceControls.FolderChooseBTN(choose:apply_quick_enhance_to_folder)': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    # Each step's switch: the record is named for the setting it writes.
    'QuickEnhanceControls.auto_levels_enabled': ('QUICK_ENHANCE_AUTO_LEVELS_ENABLED',),
    'QuickEnhanceControls.denoise_enabled': ('QUICK_ENHANCE_DENOISE_ENABLED',),
    'QuickEnhanceControls.gamma_enabled': ('QUICK_ENHANCE_GAMMA_ENABLED',),
    'QuickEnhanceControls.illumination_correction_enabled': (
        'QUICK_ENHANCE_ILLUMINATION_CORRECTION_ENABLED',
    ),
    'QuickEnhanceControls.sharpen_enabled': ('QUICK_ENHANCE_SHARPEN_ENABLED',),
    # A touch on the live view: click-to-centre.
    'ShaderViewer.scope_display_id': ('SCOPE_CLICK_TO_CENTER',),
    # Each sets the stitching mode, then chooses the folder; RUN_STITCHER's
    # mode= records which of the two ran.
    'StitchControls.fast_preview_stitch_btn': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    'StitchControls.quality_stitch_btn': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    'VerticalControl.RoundedButton(goto_bookmark)': ('GOTO_Z_BOOKMARK',),
    'VerticalControl.RoundedButton(set_all_bookmarks)': ('SET_ALL_BOOKMARKS',),
    'VerticalControl.RoundedButton(set_bookmark)': ('SET_Z_BOOKMARK',),
    # Its own record: the question it opens is the objective prompt's, whose
    # answer and Cancel are recorded as popup responses.
    'VerticalControl.assign_objective_btn': ('ASSIGN_OBJECTIVE',),
    'VerticalControl.autofocus_id': ('AUTOFOCUS',),
    'VerticalControl.find_focus_id': ('FIND_FOCUS',),
    'VerticalControl.fast_down': (_D('coarse_down'),),
    'VerticalControl.fast_up': (_D('coarse_up'),),
    'VerticalControl.home_id': ('HOME_Z',),
    'VerticalControl.obj_position': ('Z_POSITION',),
    # Narrowed to its own record: the question for the emptied slot is the
    # Session's event, whose box records its own answer.
    'VerticalControl.reset_turret_objective_btn': ('RESET_TURRET_OBJECTIVE',),
    'VerticalControl.slow_down': (_D('fine_down'),),
    'VerticalControl.slow_up': (_D('fine_up'),),
    # Narrowed to the gesture: a turret press no longer selects an objective
    # (the objective is derived from the slot). When the slot's objective is
    # unknown, the Session tells the question, and the popup records the
    # answer itself -- a path this walk does not follow.
    'VerticalControl.turret_pos_1_btn': (_D('turret_gesture'),),
    'VerticalControl.turret_pos_2_btn': (_D('turret_gesture'),),
    'VerticalControl.turret_pos_3_btn': (_D('turret_gesture'),),
    'VerticalControl.turret_pos_4_btn': (_D('turret_gesture'),),
    'VerticalControl.z_position_id': ('Z_POSITION', 'Z_POSITION_APPLIED'),
    'VideoCreationControls.FolderChooseBTN(choose:apply_video_gen_to_folder)': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    'VideoCreationControls.enable_timestamp_overlay_btn': ('VIDEO_TIMESTAMP_OVERLAY_BTN',),
    'VideoCreationControls.video_gen_fps_id': ('VIDEO_GEN_FPS',),
    'XYStageControl.IconButton:(coarse_fwd)': (_D('coarse_fwd'),),
    'XYStageControl.IconButton:(coarse_left)': (_D('coarse_left'),),
    'XYStageControl.IconButton:(fine_back)': (_D('fine_back'),),
    'XYStageControl.IconButton:(fine_fwd)': (_D('fine_fwd'),),
    'XYStageControl.RoundedButton(goto_xbookmark)': ('GOTO_X_BOOKMARK',),
    'XYStageControl.RoundedButton(goto_ybookmark)': ('GOTO_Y_BOOKMARK',),
    'XYStageControl.RoundedButton(set_xbookmark)': ('SET_X_BOOKMARK',),
    'XYStageControl.RoundedButton(set_ybookmark)': ('SET_Y_BOOKMARK',),
    'XYStageControl.fast_down': (
        _D('coarse_back'),
        _D('coarse_right'),
    ),
    'XYStageControl.home_id': ('HOME_XY',),
    'XYStageControl.slow_down': (_D('fine_right'),),
    'XYStageControl.slow_up': (_D('fine_left'),),
    'XYStageControl.x_pos_id': ('SET_X_POSITION', 'SET_X_POSITION_APPLIED'),
    'XYStageControl.y_pos_id': ('SET_Y_POSITION', 'SET_Y_POSITION_APPLIED'),
    'ZProjectionControls.FolderChooseBTN(choose:apply_zprojection_to_folder)': (
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ),
    'ZProjectionControls.zprojection_method_spinner': ('ZPROJECTION_METHOD',),
    'ZStack.zstack_aqr_btn': ('ZSTACK',),
    'ZStack.zstack_range_id': (
        _D('log_step_field'),
        _D('set_steps'),
    ),
    'ZStack.zstack_spinner': ('ZSTACK_REFERENCE_POSITION',),
    'ZStack.zstack_stepsize_id': (
        _D('log_step_field'),
        _D('set_steps'),
    ),
    # Accordion items: each records SELECT <group> <item> from
    # LoggedAccordionItem's touch handler (tests/gui_logging_census.py
    # accordion_items).
    'AccordionItemXyStageControl.<rule>': ('SETTINGS_SECTION',),
    'ChannelDrawer.<rule>': ('CHANNEL',),
    'MotionSettings.motionsettings_microscope_accordion_id': ('SETTINGS_SECTION',),
    'MotionSettings.motionsettings_postprocessing_accordion_id': ('SETTINGS_SECTION',),
    'MotionSettings.motionsettings_protocol_accordion_id': ('SETTINGS_SECTION',),
    'MotionSettings.objective_control_accordion_id': ('SETTINGS_SECTION',),
    'PostProcessingAccordion.cell_count_accordion_id': ('POST_PROCESSING_TOOL',),
    'PostProcessingAccordion.composite_gen_accordion_id': ('POST_PROCESSING_TOOL',),
    'PostProcessingAccordion.create_avi_accordion_id': ('POST_PROCESSING_TOOL',),
    'PostProcessingAccordion.quick_enhance_accordion_id': ('POST_PROCESSING_TOOL',),
    'PostProcessingAccordion.stitch_accordion_id': ('POST_PROCESSING_TOOL',),
    'PostProcessingAccordion.zprojection_accordion_id': ('POST_PROCESSING_TOOL',),
}


def _observed(found):
    """What a control reaches: literal record names, plus ``via:<helper>`` for
    each helper that computes a name from the control's own identity."""
    return set(found['static']) | {f'via:{d}' for d in found['derived']}


def test_every_kv_handler_resolves_to_a_method():
    """A binding naming a method no class defines is silently dead.

    kv resolves ``root.foo()`` at dispatch time, so a handler on the wrong
    class leaves the binding present and the control mute with no import
    error and no failing test anywhere else.
    """
    surface = census()
    dead = {k: v['unresolved'] for k, v in surface.items() if v['unresolved']}
    assert not dead, (
        f'{len(dead)} control(s) bind a handler that no class in the MRO '
        f'defines, so operating them does nothing: {dead}'
    )


def test_the_unlogged_controls_are_exactly_the_pinned_set():
    """The ratchet. A new control that logs nothing lands here and fails."""
    surface = census()
    unlogged = {k for k, v in surface.items() if not v['static'] and not v['derived']}
    new = unlogged - set(_UNLOGGED)
    assert not new, (
        f'{len(new)} control(s) reach no gui_logger record: {sorted(new)}. '
        'Operating one leaves nothing in gui_interactions.log naming it. '
        'Add the emitter, or add it to _UNLOGGED with a reason.'
    )
    fixed = set(_UNLOGGED) - unlogged
    assert not fixed, (
        f'{sorted(fixed)} now log and can come out of _UNLOGGED -- the list '
        'must not carry entries that are no longer true.'
    )


def test_every_control_still_writes_its_own_record_name():
    """The naming predicate: this control reaches THESE names, not a neighbour's.

    Presence alone is what let ten misattributed controls through commit 1's
    census. Pinning the pairing is what catches the eleventh.
    """
    surface = census()
    logged = {k: v for k, v in surface.items() if k not in _UNLOGGED}

    unpinned = sorted(set(logged) - set(_ROSTER))
    assert not unpinned, (
        f'{len(unpinned)} control(s) are not in the roster: {unpinned}. '
        'Name the record each one writes and pin it.'
    )

    gone = sorted(set(_ROSTER) - set(logged))
    assert not gone, (
        f'{len(gone)} rostered control(s) no longer bind a user event: {gone}. '
        'Remove them from the roster if the control is gone.'
    )

    changed = {
        k: {'pinned': sorted(set(_ROSTER[k])), 'now': sorted(_observed(v))}
        for k, v in logged.items()
        if set(_ROSTER[k]) != _observed(v)
    }
    assert not changed, (
        f'{len(changed)} control(s) changed the record they write: {changed}. '
        'A control writing a name that is not its own is the defect commit 2 '
        'existed to fix.'
    )


def test_no_new_kv_source_escapes_the_census():
    """Keeps the blind spot closed.

    Every census before this commit read the kv file alone, and both remaining
    unlogged controls were sitting in ``Builder.load_string`` blocks it could
    not see. A new block added without registering it would reopen exactly that
    hole, and nothing else in the suite would notice.
    """
    declared = set(LOAD_STRING_MODULES)
    actual = set(modules_holding_load_string())
    unregistered = sorted(actual - declared)
    assert not unregistered, (
        f'{unregistered} define kv rules via Builder.load_string but are not '
        'in LOAD_STRING_MODULES, so their controls are invisible to the '
        'census. Add them.'
    )
    stale = sorted(declared - actual)
    assert not stale, f'{stale} no longer hold a load_string block.'


def test_a_load_string_the_census_cannot_read_is_refused(monkeypatch, tmp_path):
    # A load_string handed a name, not a literal: its kv is unreadable without
    # running the module, so the census refuses it instead of reading nothing.
    import tests.gui_logging_census as gui_census

    module = tmp_path / 'scratch_kv_module.py'
    module.write_text("KV = '<Scratch@BoxLayout>:'\nBuilder.load_string(KV)\n")
    monkeypatch.setattr(gui_census, 'LOAD_STRING_MODULES', (str(module),))
    with pytest.raises(ValueError, match=r'scratch_kv_module\.py:2 passes Builder\.load_string'):
        gui_census.kv_sources()


def test_a_handler_written_under_its_event_is_censused(monkeypatch):
    # The Stitch buttons' shape: nothing after the colon, an assignment on the
    # first body line and the call on the second, so a reader of the first
    # line alone misses the record.
    import tests.gui_logging_census as gui_census

    scratch = (
        '<StitchControls>:\n'
        '    FolderChooseBTN:\n'
        '        id: scratch_stitch_btn\n'
        '        on_release:\n'
        "            root.stitching_mode = 'Quality'\n"
        "            self.choose('apply_stitching_to_folder')\n"
        '        disabled: app.lock.run_lockout\n'
    )
    monkeypatch.setattr(gui_census, 'kv_sources', lambda: [('scratch.kv', scratch)])
    surface = gui_census.census()
    assert 'StitchControls.scratch_stitch_btn' in surface, sorted(surface)
    assert surface['StitchControls.scratch_stitch_btn']['static'] == [
        'FOLDER_CHOOSE',
        'FOLDER_CHOOSE_OPEN',
    ]


def test_a_touch_binding_is_censused(monkeypatch):
    # A touch is a person's: the live view's click-to-centre binds one.
    import tests.gui_logging_census as gui_census

    scratch = (
        '<ShaderViewer>:\n'
        '    ScopeDisplay:\n'
        '        id: scratch_display\n'
        '        on_touch_down: self.touch(args[0], args[1])\n'
    )
    monkeypatch.setattr(gui_census, 'kv_sources', lambda: [('scratch.kv', scratch)])
    surface = gui_census.census()
    assert 'ShaderViewer.scratch_display' in surface, sorted(surface)
    assert surface['ShaderViewer.scratch_display']['static'] == ['SCOPE_CLICK_TO_CENTER']


def test_an_event_the_census_does_not_know_is_refused(monkeypatch):
    # An event in neither list is refused, naming where it is, so the next
    # new shape is read or named instead of dropped.
    import tests.gui_logging_census as gui_census

    scratch = (
        '<Scratch@BoxLayout>:\n'
        '    Button:\n'
        '        id: scratch_btn\n'
        '        on_double_tap: root.scratch_handler()\n'
    )
    monkeypatch.setattr(gui_census, 'kv_sources', lambda: [('scratch.kv', scratch)])
    with pytest.raises(ValueError, match=r'scratch\.kv:4 binds on_double_tap'):
        gui_census.census()


def test_an_accordion_item_that_records_nothing_is_reported(monkeypatch):
    # The census's known positive for accordion items: a plain AccordionItem,
    # and a LoggedAccordionItem missing its item name, both reach no record.
    import tests.gui_logging_census as gui_census

    scratch = (
        '<Scratch@BoxLayout>:\n'
        '    Accordion:\n'
        '        AccordionItem:\n'
        '            id: plain_item\n'
        "            title: 'Plain'\n"
        '        LoggedAccordionItem:\n'
        '            id: half_named_item\n'
        "            log_group: 'SETTINGS_SECTION'\n"
        '        LoggedAccordionItem:\n'
        '            id: named_item\n'
        "            log_group: 'SETTINGS_SECTION'\n"
        "            log_item: 'NAMED'\n"
    )
    monkeypatch.setattr(gui_census, 'kv_sources', lambda: [('scratch.kv', scratch)])
    items = gui_census.accordion_items()
    assert items['Scratch.plain_item']['static'] == []
    assert items['Scratch.half_named_item']['static'] == []
    assert items['Scratch.named_item']['static'] == ['SETTINGS_SECTION']


def test_no_person_record_is_written_on_a_value_change():
    """A value change fires for the app's write as much as for a person's.

    A ``SELECT`` / ``SLIDER`` / ``TOGGLE`` / ``BUTTON`` / ``TEXT_INPUT`` written
    from ``on_text`` / ``on_value`` / ``on_active`` / ``on_state`` therefore
    records a pick nobody made whenever the app writes the control -- the
    startup restore, a redraw, a put-back. A person's record is written from
    an event only a person raises (a spinner's pick, a slider's release, a
    press). A handler that returns on ``self._initializing`` before its record
    is the layer panel's, which writes its own controls with it set.
    """
    found = person_records_on_value_changes()
    assert not found, (
        f'{len(found)} value-change binding(s) write a person record: {found}. '
        'Record the person from the pick or the release, not the value change.'
    )


# Callers that run only on a person's act though no kv binding names them.
_PERSON_CALLERS = {
    # A native file dialog's result: the person's pick, delivered by the OS
    # dialog rather than a widget event; the pick's record, and the run it
    # starts, are that person's.
    'handle_selection': "the file dialog's result",
    'on_selection_function': "the file dialog's result",
}


def test_the_app_never_calls_a_persons_handler():
    """A function that writes a person record, called by the app, records a person who did nothing.

    Matched by name over every Python call in ``ui/`` and ``lumaviewpro.py``
    made from outside a person's path (a kv binding on a person-only event,
    a widget's touch handler, or a caller in ``_PERSON_CALLERS``), so a new
    caller fails here rather than in a bundle.
    """
    found = [
        site
        for site in person_handlers_called_from_python()
        if site.split(' ')[1] not in _PERSON_CALLERS
    ]
    assert not found, (
        f'{len(found)} call(s) of a person handler from app code: {found}. '
        'Call the effect by its own name; the record belongs to the person.'
    )


def test_a_pick_spinner_that_names_no_record_is_reported(monkeypatch):
    # The census's known positive for spinners: a PickSpinner with no
    # log_name writes nothing from its pick.
    import tests.gui_logging_census as gui_census

    scratch = (
        '<Scratch@BoxLayout>:\n'
        '    PickSpinner:\n'
        '        id: unnamed_spinner\n'
        '        text_follows_pick: True\n'
        '    PickSpinner:\n'
        '        id: named_spinner\n'
        "        log_name: 'TILING'\n"
    )
    monkeypatch.setattr(gui_census, 'kv_sources', lambda: [('scratch.kv', scratch)])
    spinners = gui_census.pick_spinners()
    assert spinners['Scratch.unnamed_spinner']['static'] == []
    assert spinners['Scratch.named_spinner']['static'] == ['TILING']


def test_a_restore_runs_a_handler_once():
    """Writing a widget's text runs its ``on_text`` handler; calling it as well runs it twice.

    The settings restore wrote the binning spinner and then called its handler,
    so every cold start applied the stored binning twice; the labware and
    video-format restores had the same shape. A function that writes a
    widget's text leaves its handler to that write.
    """
    found = handlers_run_twice_by_a_write()
    assert not found, (
        f'{len(found)} function(s) write a widget and call its on_text handler too: {found}. '
        'The write already runs the handler.'
    )
