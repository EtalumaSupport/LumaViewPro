# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Post Processing's sections, Object Analysis among them, build from a simulated capture's files, through the API.

The drive (``post_processing_drive.py``) runs in a process of its own, in an
installation of its own, since it brings a session up from that folder: a
five-slice brightfield z-stack is saved, then each section's buttons are
pressed on the offscreen platform. What lands on
disk is the API's; what the panel shows is its answer. The window check
runs the panel in the real window on the native platform.
"""

import json
import pathlib

import pytest

from _lumascope.modules.image_utils import IMAGE_SUFFIXES
from qt.testing import make_installation

pytestmark = pytest.mark.slow


def _drive(installation) -> dict:
    done = installation.run_drive(
        'post_processing_drive',
        str(installation.root),
        str(installation.root / 'panel.png'),
        timeout_s=400,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_panels_build_count_and_report_on_a_saved_z_stack():
    """Each build's folder asked at the press, Z-Project, Quick Enhance, a switch, a refused folder, a method round trip and a count.

    - The six tools are framed boxes in Kivy's order, every one open, with
      no accordion to open one, each following the box above it with no
      empty band, as the Engineering section draws a plugin's tabs.
    - Each build runs under Kivy's progress popup, holding the window,
      titled and worded as Kivy's, which shows the build's own words for what
      it made and then goes (PP14-PP16, PP57, PP24-PP40's titles).
    - Z-Project on the stack's folder makes the one maximum projection.
    - Quick Enhance of one slice writes the enhanced file and its recipe
      beside it, and holds the enhanced image in the live view.
    - The popup's button is the build's Stop; Escape, its Close, takes it
      off the screen at once; the build runs on, and the panel still has its
      end, with nothing reported when it answers.
    - A switch click writes its setting, and the switch shows the store.
    - A folder that is not there is the API's refusal: the popup goes with
      no outcome shown.
    - A method saved at 35 % and loaded back, each through its button and a
      dialog opened in the live folder, is the method the panel holds, and
      the count of the folder by it writes one results row per slice.
    - Load Image shows a slice outlined by the method, the size sliders
      sized on the image; a threshold change leaves the preview until Apply
      Method to Preview counts it again by the method as it stands, as
      Kivy's (PP42, PP44, PP45, PP59).
    - The Pixel Ratio box takes a typed number as the method's scale;
      words that spell none are the session's refusal, the box showing the
      method's scale again; blank is each image's own scale (PP46).
    - Plot opens Object Plotting: the count's results loaded, an axis
      picked on each picker and a trendline, a title typed, and the graph
      saved as a PNG by the session, each dialog opened in the live folder.
    - Object Analysis and Object Plotting, held in the window with no title
      bar, each close from its Close and from Escape, pressed through the
      hold; once both are gone nothing holds the window.
    """
    installation = make_installation(prefix='lvp_qt_pp_test_')
    try:
        shown = _drive(installation)
        # Kivy's six tools in Kivy's order, each a framed box, every one open.
        assert shown['box_titles'] == [
            'Create Video',
            'Stitch',
            'Composite Generation',
            'Z-Projection',
            'Quick Enhance',
            'Object Analysis',
        ]
        assert shown['every_box_shown']
        assert shown['tool_boxes'] == 0
        # Each box follows the one above it, never held down by an empty band.
        assert shown['widest_gap_between_boxes'] < 20, shown['widest_gap_between_boxes']
        # Each build section's rows in Kivy's order, words and tooltips (PP19, PP21, PP23,
        # PP25, PP27, PP29, PP33; Quick Enhance's buttons carry no tooltip, PP38).
        fps_tip = (
            'Playback FPS for video creation\n(blank = as recorded: each frame at its own time)'
        )
        overlay_tip = 'Add real time values to lower left corner of video'
        assert shown['pages']['Create Video'] == [
            ['QPushButton', 'Create Video...', 'Combines sequential images into a video file'],
            ['QLabel', 'Frames/Second', fps_tip],
            ['CommitBox', '', fps_tip],
            ['QLabel', 'Overlay Timestamp', overlay_tip],
            ['QCheckBox', '', overlay_tip],
        ]
        assert [row[:2] for row in shown['pages']['Stitch']] == [
            ['QPushButton', 'Quality Stitch'],
            ['QPushButton', 'Fast Preview Stitch'],
        ]
        assert shown['pages']['Composite Generation'] == [
            [
                'QPushButton',
                'Create Composites...',
                'Combine fluorescence images and one transmitted image in Protocol data folder',
            ],
        ]
        assert shown['pages']['Z-Projection'] == [
            ['QPushButton', 'Z-Project Folder...', 'Creates single image from Z-stacks'],
            ['QLabel', 'Method', 'Select projection type'],
            ['QComboBox', '', 'Select projection type'],
        ]
        enhance = shown['pages']['Quick Enhance']
        assert enhance[:2] == [
            ['QPushButton', 'Enhance image...', ''],
            ['QPushButton', 'Enhance folder...', ''],
        ]
        assert [row[:2] for row in enhance[2:]] == [
            ['QLabel', 'Auto-levels'],
            ['QCheckBox', ''],
            ['QLabel', 'Gamma'],
            ['QCheckBox', ''],
            ['QLabel', 'Even illumination'],
            ['QCheckBox', ''],
            ['QLabel', 'Denoise'],
            ['QCheckBox', ''],
            ['QLabel', 'Sharpen'],
            ['QCheckBox', ''],
        ]
        # Object Analysis holds Analyze and Plot, each opening Kivy's popup over the window (PP4, PP41).
        assert shown['pages']['Object Analysis'] == [
            ['QPushButton', 'Analyze', 'Count and measure objects in images'],
            ['QPushButton', 'Plot', ''],
        ]
        assert shown['analysis_dialog'] == {
            'title': 'Post Processing - Object Analysis',
            'holds': True,
            'shown': True,
            'share': [0.85, 0.85],
        }
        # Its controls in Kivy's order and words (PP43, PP46-PP48, PP53-PP56).
        rows = shown['analysis_rows']
        assert rows[:4] == [
            ['QPushButton', 'Load Image'],
            ['QLabel', 'Pixel Ratio'],
            ['CommitBox', ''],
            ['QLabel', 'pixels/um'],
        ]
        labels = [words for kind, words in rows if kind == 'QLabel' and words]
        assert labels[2] == 'Fluorescent Image'
        assert 'Threshold' in labels
        buttons = [words for kind, words in rows if kind in ('QPushButton', 'WordsButton')]
        assert buttons == [
            'Load Image',
            'Apply Method to Preview',
            'Save Method As...',
            'Load Method',
            'Apply Method to Folder',
        ]
        # Quick Enhance grays while its build runs and comes back at the answer (PP8).
        assert shown['enhance_grayed'] and shown['enhance_back']
        assert len(shown['slices']) == 5
        assert shown['projected']
        projection_popup = shown['projection_popup']
        assert projection_popup['title'] == 'Z-Projection' and projection_popup['gone']
        assert projection_popup['holds'] is True
        assert projection_popup['words'] == ['Generating Z-Projection images...', 'Success.']
        # The outcome is up 2 s, as Kivy's (PP14).
        assert 1.8 <= projection_popup['last_held_s'] < 3.5
        assert shown['projections'] == ['ZProject/ZStack_BF_0000_zproj_max.tiff']
        assert shown['enhanced']
        enhance_popup = shown['enhance_popup']
        assert enhance_popup['title'] == 'Enhance' and enhance_popup['gone']
        assert enhance_popup['words'][-1] == 'Enhance complete.'
        assert shown['cancel'] == ['Enhance', 'Stop', True, True]
        assert shown['enhanced_files'] == [
            'ZStack_BF_Z0_0000_enhanced.recipe.json',
            'ZStack_BF_Z0_0000_enhanced.tiff',
        ]
        # One held image per enhance: the cancelled one's popup went, its build ran on.
        assert [shape[:2] for shape, _bits, _s in shown['held']] == [[1900, 1900]] * 2
        before, after, switch_shows = shown['denoise']
        assert after is (not before) and switch_shows is after
        assert shown['refused_cleared']
        assert shown['refused_popup']['words'] == ['Generating Z-Projection images...']
        assert shown['method_loaded_threshold']
        # Each filter is a range slider set by hand, as Kivy's (PP49-PP52).
        assert shown['filter_rows'] == [
            ['Area', 'Area limits for objects'],
            ['Perimeter', 'Perimeter limits for objects'],
            ['Sphericity', 'Roundness limits for objects'],
            ['Min Intensity', 'Minimum intensity for objects'],
            ['Mean Intensity', 'Mean intensity for objects'],
            ['Max Intensity', 'Maximum intensity for objects'],
        ]
        assert shown['sphericity_set'] == [0.3, 1.0]
        assert shown['sphericity_words'] == '0.3-1.0'
        low, high = shown['area_halved']
        assert low is None and high is not None and high > 0
        assert shown['area_open'] == [None, None]
        assert shown['area_words'] == 'any \u03bcm\u00b2'
        assert shown['counted'] and shown['results_rows'] == 5
        count_popup = shown['count_popup']
        assert count_popup['title'] == 'Processing Cell Count Method' and count_popup['gone']
        assert count_popup['words'][0].startswith('Applying method to folder: ')
        assert count_popup['words'][0].endswith(pathlib.Path(shown['run_dir']).name)
        assert count_popup['words'][-1].startswith('Counted cells in 5 image(s).')
        # Files left out of the count hold the outcome 5 s, as Kivy's (PP57).
        assert 'Left out:' in count_popup['words'][-1]
        assert 4.8 <= count_popup['last_held_s'] < 7
        assert shown['last_save_folder'] == shown['run_dir']
        # The slice previewed, outlined, at its own size; the area slider stands for the image's sizes.
        assert shown['preview_size'] == [1900, 1900]
        bound, on_image, with_no_image = shown['area_on_image']
        assert bound == pytest.approx(on_image) and on_image != pytest.approx(with_no_image)
        assert shown['preview_counts_ended'] == [True, True]
        assert shown['unchanged_by_threshold']
        assert shown['reapplied']
        assert shown['typed_scale'] == 4
        assert shown['refused_scale'] == [4, '4']
        assert shown['blank_scale'] is None
        # Each build asks for its folder at the press, as Kivy's buttons do, titled
        # by Kivy's context and opened where the session says its captures are
        # (PP9, PP11, PP36, PP56); a cancel starts nothing. The stack is a
        # manual one, and no protocol has run, so there is no ProtocolData.
        live = shown['live_folder']
        stacks = str(pathlib.Path(live) / 'Manual' / 'Z-Stacks')
        assert shown['folders_asked'] == [
            ['Select folder (apply_video_gen_to_folder)', live],
            ['Select folder (apply_zprojection_to_folder)', stacks],
            ['Select folder (apply_zprojection_to_folder)', stacks],
            ['Select folder (apply_cell_count_method_to_folder)', live],
        ]
        assert shown['cancelled_idle']
        # Plot opens Object Plotting over the window, its form in Kivy's order
        # and words, the empty frame drawn at the open (PP60, PP61, PP63-PP67).
        assert shown['plotting_dialog'] == {
            'title': 'Post Processing - Object Plotting',
            'holds': True,
            'shown': True,
            'share': [0.85, 0.85],
        }
        # [title, way, on top when pressed, still shown]
        assert shown['closed'] == [
            ['Post Processing - Object Plotting', 'Close', True, False],
            ['Post Processing - Object Analysis', 'Escape', True, False],
            ['Post Processing - Object Plotting', 'Escape', True, False],
            ['Post Processing - Object Analysis', 'Close', True, False],
        ]
        assert shown['held_after_closes'] == [True, True]
        assert shown['plotting_rows'] == [
            ['QPushButton', 'Load Object-Analysis Data'],
            ['QLabel', 'Graph Title'],
            ['CommitBox', ''],
            ['QLabel', 'X-Axis Label'],
            ['CommitBox', 'X-Axis'],
            ['QLabel', 'X-Axis Data'],
            ['QComboBox', ''],
            ['QLabel', 'Y-Axis Label'],
            ['CommitBox', 'Y-Axis'],
            ['QLabel', 'Y-Axis Data'],
            ['QComboBox', ''],
            ['QLabel', 'Trendline'],
            ['QComboBox', ''],
            ['QPushButton', 'Save Graph as PNG'],
        ]
        assert shown['empty_frame']
        # The loaded file's columns are the session's answer for it (PP62, PP65).
        assert shown['loaded_axes'] == shown['offered_axes']
        assert all(shown['offered_axes'])
        # A picked column is shown, and its axis's label takes its name (PP64, PP66).
        x_axis, y_axis = shown['axes_chosen']
        assert shown['picked'] == [x_axis, x_axis, y_axis, y_axis]
        # The trendlines are None and the kinds the session says the axes take (PP67).
        assert shown['trendlines'] == ['None', *shown['offered_trendlines']]
        # A kind picked before the axes, which a time X does not take, is still
        # shown, as Kivy's, and the draw a Y asks for is the session's refusal.
        kinds_on_time, shown_on_time = shown['kept_on_time']
        assert 'Power' not in shown['offered_trendlines_on_time']
        assert kinds_on_time == ['None', *shown['offered_trendlines_on_time'], 'Power']
        assert shown_on_time == 'Power'
        assert shown['refused_on_time'] == 'None'
        # Grayed while another client holds the scope, and back after.
        assert shown['plot_lock'] == [True, True]
        # A fit the session refuses (one distinct scan) leaves None, and the next
        # axis change does not ask for it again, as Kivy's (PP67).
        assert shown['refused_trendline'] == 'None'
        assert shown['after_axis_change'] == 'None'
        # A fit it draws (against z) is shown, and the graph redrawn with it (PP68).
        assert shown['trendline_shown'] == 'Linear'
        assert shown['redrawn']
        # The graph is saved as the PNG chosen, by the session (PP69).
        assert shown['graph_saved']
        # The method's save and load dialogs open in the live folder, as Kivy's
        # file dialogs do, though a save has since landed in the stack's folder (PP12).
        images = f'Images ({" ".join(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES))})'
        assert shown['files_asked'] == [
            ['Save the cell-count method', live, 'Method (*.json)'],
            ['Load a cell-count method', live, 'Method (*.json)'],
            ['Select example image to configure analysis settings', live, images],
            ['Load Object-Analysis Data', live, 'CSV (*.csv)'],
            ['Save Graph as PNG', live, 'PNG (*.png)'],
        ]
        interactions = (installation.log_dir / 'gui_interactions.log').read_text()
        assert 'FOLDER_CHOOSE context=apply_video_gen_to_folder canceled' in interactions
        assert 'RUN_VIDEO_GEN' not in interactions
        # Close is the person's answer to the popup, recorded CANCEL as
        # Kivy's; Kivy logs no press of its own for a Quick Enhance or a
        # count, only their file questions.
        assert 'POPUP_RESPONSE CANCEL | Enhance' in interactions
        assert 'DIALOG_CLOSED | Z-Projection' in interactions
        assert 'BUTTON QUICK_ENHANCE' not in interactions
        assert 'BUTTON APPLY_CELL_COUNT_TO_FOLDER' not in interactions
        # Plot's open, each pick, and the title once as committed, not per keystroke.
        assert 'BUTTON OPEN_GRAPHING' in interactions
        assert f'SELECT GRAPHING_X_AXIS {x_axis}' in interactions
        assert f'SELECT GRAPHING_Y_AXIS {y_axis}' in interactions
        assert interactions.count('SELECT TRENDLINE Linear') == 2
        assert interactions.count('TEXT_INPUT GRAPH_TITLE') == 1
        assert 'TEXT_INPUT GRAPH_TITLE Counts' in interactions
        assert 'FILE_CHOOSE context=load_cell_count_input_image path=' in interactions
        assert 'BUTTON APPLY_METHOD_TO_PREVIEW' in interactions
        assert 'TEXT_INPUT CELL_COUNT_PIXELS_PER_UM four' in interactions
        assert 'TEXT_INPUT CELL_COUNT_PIXELS_PER_UM_APPLIED 4' in interactions
        log = (installation.log_dir / 'lumaviewpro.log').read_text(errors='replace')
        assert '(path_not_found)' in log
        assert '[UI:TRENDLINE] Fit Not Possible (fit_impossible)' in log
        assert '[UI:GRAPHING_Y_AXIS]' in log and '(not_offered)' in log
        assert '[UI:CELL_COUNT_PIXELS_PER_UM]' in log and '(method_invalid)' in log
        errors = [
            line
            for line in installation.errors_log().splitlines()
            if '[ERROR]' in line or '[CRITICAL]' in line
        ]
        assert errors == []
    finally:
        installation.remove()


@pytest.mark.native_windows
def test_post_processing_opens_in_the_window_and_it_closes_cleanly():
    """Registered, Post Processing (Object Analysis among its sections) is built over the live session
    and opened without a raise."""
    installation = make_installation(prefix='lvp_qt_pp_win_')
    try:
        for title in ('Post Processing',):
            done = installation.run_host(
                '--simulate', '--quit-after=4', f'--show-panel={title}', background=True
            )
            assert done.returncode == 0, done.stderr[-4000:]
        errors = [
            line
            for line in installation.errors_log().splitlines()
            if '[ERROR]' in line or '[CRITICAL]' in line
        ]
        assert errors == []
    finally:
        installation.remove()
