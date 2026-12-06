# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Post Processing's sections, Object Analysis among them, build from a simulated capture's files, through the API.

The drive (``post_processing_drive.py``) runs in a process of its own, in an
installation of its own, since it brings a session up from that folder: a
five-slice brightfield z-stack is saved, then each section's buttons are
pressed on the offscreen platform, its section opened first. What lands on
disk is the API's; what the panel shows is its answer. The window check
runs the panel in the real window on the native platform.
"""

import json
import os
import pathlib
import subprocess
import sys

import pytest

from qt.testing import make_installation

pytestmark = pytest.mark.slow


def _drive(installation) -> dict:
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    done = subprocess.run(
        [
            sys.executable,
            str(installation.root / 'qt' / 'tests' / 'post_processing_drive.py'),
            str(installation.root),
            str(installation.root / 'panel.png'),
        ],
        cwd=installation.root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=400,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_panels_build_count_and_report_on_a_saved_z_stack():
    """Each build's folder asked at the press, Z-Project, Quick Enhance, a switch, a refused folder, a method round trip and a count.

    - Each build runs under Kivy's progress popup, modal over the window,
      titled and worded as Kivy's, which shows the build's own words for what
      it made and then goes (PP14-PP16, PP57, PP24-PP40's titles).
    - Z-Project on the stack's folder makes the one maximum projection.
    - Quick Enhance of one slice writes the enhanced file and its recipe
      beside it, and holds the enhanced image in the live view.
    - Cancel takes the popup off the screen at once; the build runs on, and
      the panel still has its end, with nothing reported when it answers.
    - A switch click writes its setting, and the switch shows the store.
    - A folder that is not there is the API's refusal: the popup goes with
      no outcome shown.
    - A method saved at 35 % and loaded back, each through its button and a
      dialog opened in the live folder, is the method the panel holds, and
      the count of the folder by it writes one results row per slice.
    """
    installation = make_installation(prefix='lvp_qt_pp_test_')
    try:
        shown = _drive(installation)
        # Kivy's six sections, in Kivy's order under Kivy's records, Create Video open at start.
        assert shown['sections'] == [
            ['Create Video', 'VIDEO'],
            ['Stitch', 'STITCH'],
            ['Composite Generation', 'COMPOSITE'],
            ['Z-Projection', 'Z_PROJECTION'],
            ['Quick Enhance', 'QUICK_ENHANCE'],
            ['Object Analysis', 'OBJECT_ANALYSIS'],
        ]
        assert shown['open_at_start'] == 'Create Video'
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
        # Object Analysis holds Analyze, which opens Kivy's popup over the window (PP4, PP41).
        assert shown['pages']['Object Analysis'] == [
            ['QPushButton', 'Analyze', 'Count and measure objects in images'],
        ]
        assert shown['analysis_dialog'] == {
            'title': 'Post Processing - Object Analysis',
            'modal': 'ApplicationModal',
            'shown': True,
            'share': [0.85, 0.85],
        }
        # Its controls in Kivy's order and words (PP43, PP47, PP48, PP53-PP56); the
        # pixel ratio is shown, not typed, until the API offers it (PP46).
        rows = shown['analysis_rows']
        labels = [words for kind, words in rows if kind == 'QLabel' and words]
        assert labels[:3] == ['Pixel Ratio', 'pixels/um', 'Fluorescent Image']
        assert 'Threshold' in labels
        buttons = [words for kind, words in rows if kind == 'QPushButton']
        assert buttons[:2] == ['Save Method As...', 'Load Method']
        assert buttons[-1] == 'Apply Method to Folder'
        # Quick Enhance greys while its build runs and comes back at the answer (PP8).
        assert shown['enhance_greyed'] and shown['enhance_back']
        assert len(shown['slices']) == 5
        assert shown['projected']
        projection_popup = shown['projection_popup']
        assert projection_popup['title'] == 'Z-Projection' and projection_popup['gone']
        assert projection_popup['modal'] == 'ApplicationModal'
        assert projection_popup['words'] == ['Generating Z-Projection images...', 'Success.']
        # The outcome is up 2 s, as Kivy's (PP14).
        assert 1.8 <= projection_popup['last_held_s'] < 3.5
        assert shown['projections'] == ['ZProject/ZStack_BF_0000_zproj_max.tiff']
        assert shown['enhanced']
        enhance_popup = shown['enhance_popup']
        assert enhance_popup['title'] == 'Enhance' and enhance_popup['gone']
        assert enhance_popup['words'][-1] == 'Enhance complete.'
        assert shown['cancel'] == ['Enhance', True, True]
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
        # The method's save and load dialogs open in the live folder, as Kivy's
        # file dialogs do, though a save has since landed in the stack's folder (PP12).
        assert shown['files_asked'] == [
            ['Save the cell-count method', live, 'Method (*.json)'],
            ['Load a cell-count method', live, 'Method (*.json)'],
        ]
        interactions = (installation.log_dir / 'gui_interactions.log').read_text()
        assert 'FOLDER_CHOOSE context=apply_video_gen_to_folder canceled' in interactions
        assert 'RUN_VIDEO_GEN' not in interactions
        # Cancel is the person's answer to the popup; Kivy logs no press of its
        # own for a Quick Enhance or a count, only their file questions.
        assert 'POPUP_RESPONSE CANCEL | Enhance' in interactions
        assert 'DIALOG_CLOSED | Z-Projection' in interactions
        assert 'BUTTON QUICK_ENHANCE' not in interactions
        assert 'BUTTON APPLY_CELL_COUNT_TO_FOLDER' not in interactions
        log = (installation.log_dir / 'lumaviewpro.log').read_text(errors='replace')
        assert '(path_not_found)' in log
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
                '--simulate', '--no-engineering', '--quit-after=4', f'--show-panel={title}'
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
