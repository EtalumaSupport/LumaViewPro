# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt host: it brings a simulated scope up, draws the camera's frames, and closes, in an installation of its own.

Each window runs as its own process from a folder ``qt.testing`` builds, so
its settings, live folder, logs and lock port are its own: the folder is the
isolation under test as much as the window is. The window needs a display
(the native platform); it closes itself (``--quit-after``).
"""

import concurrent.futures
import json
import sys

import pytest

from qt.testing import drive_report, install_plugin, make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]


def _run_lit_window(installation, seconds: float = 3.0) -> dict:
    """Run the window on ``installation``, its shown channel lit, and return its figures; assert a clean exit."""
    stats_path = installation.root / 'stats.json'
    done = installation.run_host(
        '--simulate',
        '--light',
        f'--quit-after={seconds}',
        f'--stats={stats_path}',
        background=True,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(stats_path.read_text())


def test_the_window_draws_every_delivered_frame_and_closes_cleanly():
    """Brought up through the session factory and the startup motion, the live view draws the camera's frames as they arrive.

    The frames drawn are the frames delivered: the display's rate is the
    camera's, within the window's last second, and the last frame is lit.
    The run leaves its logs in its own installation and logs no error.
    """
    installation = make_installation(prefix='lvp_qt_test_')
    try:
        figures = _run_lit_window(installation)
        assert figures['frames_drawn'] > 0
        assert figures['display_fps'] >= 0.8 * figures['camera_fps']
        assert figures['last_frame']['max'] > 0
        assert figures['arrival_to_swap_ms'] is not None
        assert (installation.log_dir / 'lumaviewpro.log').exists()
        errors = [
            line
            for line in installation.errors_log().splitlines()
            if '[ERROR]' in line or '[CRITICAL]' in line
        ]
        assert errors == []
    finally:
        installation.remove()


def test_a_simulator_flag_the_shared_parse_refuses_stops_the_launch_in_its_words():
    """A bad ``--sim-slide`` stops the launch before a window opens, with the shared parse's words and no traceback.

    The window reads its ``--sim-*`` flags through ``sim_launch``, as Kivy's
    launcher does, so it takes the same nine and refuses in the same words.
    """
    installation = make_installation(prefix='lvp_qt_bad_flag_')
    try:
        done = installation.run_host('--simulate', '--sim-slide=glass', background=True)
        assert done.returncode == 1, done.stderr[-4000:]
        assert 'Traceback' not in done.stderr, done.stderr[-4000:]
        assert done.stderr.strip().endswith(
            "--sim-slide=cells|ronchi[:LINES_PER_MM]|images:<folder>: 'glass' is not a valid Slide"
        ), done.stderr[-4000:]
    finally:
        installation.remove()


def test_a_flag_that_acts_only_at_the_automatic_close_is_refused_without_quit_after():
    """``--light``, ``--show-panel``, ``--screenshot`` and ``--stats`` without ``--quit-after`` stop the launch, named.

    Each acts only in the automatic close's run (``_finish_automatically``),
    so given alone it would do nothing and say nothing. The parse refuses it
    before a window opens: argparse's usage exit, naming the flag and
    ``--quit-after``.
    """
    installation = make_installation(prefix='lvp_qt_quit_after_')
    try:
        unrefused = {}
        for flag in ('--light', '--show-panel=Image', '--screenshot=shot.png', '--stats=s.json'):
            # Unrefused, the window opens and runs on: the bound ends it, red.
            done = installation.run_host('--simulate', flag, background=True, timeout_s=60)
            name = flag.split('=')[0]
            if not (
                done.returncode == 2
                and 'Traceback' not in done.stderr
                and f'{name} acts only with --quit-after' in done.stderr
            ):
                unrefused[flag] = (done.returncode, done.stderr[-800:])
        assert unrefused == {}
    finally:
        installation.remove()


def test_two_windows_run_at_once_each_in_its_own_installation():
    """Two windows on two installations run together: neither is refused by the other's instance lock, and both draw."""
    installations = [make_installation(prefix=f'lvp_qt_pair{n}_') for n in (1, 2)]
    try:
        assert installations[0].lock_port != installations[1].lock_port
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            figures = list(pool.map(_run_lit_window, installations))
        for each in figures:
            assert each['frames_drawn'] > 0
    finally:
        for installation in installations:
            installation.remove()


def test_a_take_back_that_raises_at_the_close_is_shown_and_the_window_still_closes():
    """A held control session is taken back before the close mutes the notifications: its raise is shown, unasked.

    The take-back is the window's (``CLOSE_TAKE_BACK_CONTROL``), made while it
    still listens, so a refusal reaches the person as Kivy's does; the close
    then goes on and the window exits.
    """
    installation = make_installation(prefix='lvp_qt_close_test_')
    try:
        done = installation.run_drive('close_drive', timeout_s=300)
        report = drive_report(done, 'CLOSE_DRIVE_REPORT ')
        assert report['exit'] == 0
        (post,) = [p for p in report['posts'] if p['category'] == 'UI:CLOSE_TAKE_BACK_CONTROL']
        assert post['shown'] is True
        assert post['solicited'] is False
    finally:
        installation.remove()


# A plugin that registers a panel at the one mount, installed as pip installs
# one: its module and the entry point the session discovers it by.
_MOUNT_PLUGIN = """
from _lumascope.modules.plugins import PluginSpec

spec = PluginSpec(
    name='qt_test_mount_plugin',
    version='1.0.0',
    requires_lvp_version='>=4.0.0',
    description='Registers a panel at the left sidebar accordion.',
)
built = False


def _build():
    global built
    built = True
    raise AssertionError('the Qt window called a mount builder')


def register(ctx):
    ctx.plugins.ui.register(spec, 'left_sidebar.accordion', _build)
"""


# A plugin that registers both: a panel described as data, which the window
# draws as a left section, and a panel at the Kivy mount, which it neither builds nor names.
_PANEL_PLUGIN = """
import threading
import time

from _lumascope.modules.plugins import PluginSpec
from lumascope import NumberField, Panel, PanelRunResult, RunButton, Tab

spec = PluginSpec(
    name='qt_test_panel_plugin',
    version='1.0.0',
    requires_lvp_version='>=4.0.0',
    description='Registers a described panel and a Kivy mount.',
)


started = threading.Event()
# What each call of the held run's stop was told: True for the close's.
stop_told = []
# What each question of the asking run was answered.
answers = []


def _build():
    raise AssertionError('the Qt window called a mount builder')


def _hold(inputs):
    stopped = threading.Event()

    def on_stop(closing):
        stop_told.append(closing)
        stopped.set()

    inputs.on_stop(on_stop)
    started.set()
    stopped.wait(60)
    # A moment's unwinding after the stop, so the close waits on the run.
    time.sleep(1)
    return PanelRunResult('held')


def _ask(inputs):
    answers.append(inputs.ask('Go on?'))
    return PanelRunResult('asked')


def register(ctx):
    ctx.plugins.panels.register(
        spec,
        Panel(
            'Test Panel',
            (
                Tab(
                    'Main',
                    (
                        NumberField('n', 'N'),
                        RunButton('go', 'Go', lambda i: PanelRunResult('ok')),
                        RunButton('hold', 'Hold', _hold),
                        RunButton('ask', 'Ask', _ask),
                    ),
                ),
            ),
        ),
    )
    ctx.plugins.ui.register(spec, 'left_sidebar.accordion', _build)
"""


def _plugins_read(*flags: str, test_plugins: bool = False) -> dict:
    """Start the window with ``flags``; the plugins its session loaded, its engineering mode, its left sections, docks and Window menu, and its warnings at the start's end.

    ``test_plugins`` installs two plugins first: one that registers a panel
    at the Kivy window's mount only, and one that registers a described
    panel and a Kivy mount.
    """
    installation = make_installation(prefix='lvp_qt_plugins_test_')
    try:
        if test_plugins:
            install_plugin(installation.root, 'qt_test_mount_plugin', _MOUNT_PLUGIN)
            install_plugin(installation.root, 'qt_test_panel_plugin', _PANEL_PLUGIN)
        done = installation.run_drive('plugins_drive', *flags, timeout_s=300)
        report = drive_report(done, 'PLUGINS_DRIVE_REPORT ')
        assert report['exit'] == 0, report
        return report
    finally:
        installation.remove()


@pytest.fixture(scope='module')
def left_out() -> dict:
    """One ``--no-engineering`` start, with the two test plugins installed: what three tests read, for one window's start."""
    return _plugins_read('--no-engineering', test_plugins=True)


def test_the_window_loads_the_plugins_and_no_engineering_leaves_out_the_engineering_plugin(
    left_out,
):
    """By the start's end the session has its plugins, the built-in stitcher among them, as Kivy's has.

    ``--no-engineering`` leaves the engineering plugin out and engineering
    mode off. Without it, engineering mode is on exactly when the engineering
    plugin is installed here and loaded, since its load switches it on.
    """
    assert left_out['asked'] is True
    assert 'stitcher' in left_out['loaded']
    assert 'etaluma_engineering' not in left_out['loaded']
    assert left_out['not_loaded'] == []
    assert left_out['engineering_mode'] is False

    plain = _plugins_read()
    assert 'stitcher' in plain['loaded']
    assert plain['not_loaded'] == []
    assert plain['engineering_mode'] is ('etaluma_engineering' in plain['loaded'])


def test_a_plugin_panel_the_window_cannot_attach_is_named_once_in_the_log_and_never_built(left_out):
    """A plugin's panel registered at the Kivy window's mount is not attached, and the log says so.

    Its builder answers a Kivy widget, so the Qt window never calls it; it
    logs one warning naming the plugin and the mount instead of dropping the
    panel without a word, and the plugin stays loaded.
    """
    assert 'qt_test_mount_plugin' in left_out['loaded']
    assert left_out['mount_built'] is False
    # The log line is the product here: it is all the window does with the mount.
    named = [w for w in left_out['warnings'] if 'qt_test_mount_plugin' in w]
    assert named == [
        '[LVP Qt    ] The qt_test_mount_plugin plugin registered a panel at '
        "left_sidebar.accordion, the Kivy window's; this window draws only a panel "
        'described as data (lumascope.Panel), so it is not shown.'
    ]


def test_a_described_panel_is_the_last_left_section_and_its_kivy_mount_is_not_named(left_out):
    """A plugin that registered a described panel has it as a section of the left panel, after every built-in one.

    Where Kivy appended a plugin's item to its accordion. The window has no
    dock and no Window menu for it. The same plugin's Kivy mount is never
    built, and the log does not name it as missing: the plugin's panel is shown.
    """
    assert 'qt_test_panel_plugin' in left_out['loaded']
    assert left_out['sections'][-2:] == ['Session', 'Test Panel']
    assert left_out['docks'] == 0
    assert left_out['window_menu'] is False
    assert [w for w in left_out['warnings'] if 'qt_test_panel_plugin' in w] == []


def test_the_close_stops_a_live_panel_run_for_the_close_and_names_it_while_it_waits():
    """A panel run live at the close is told it is the close's stop, and the close waits for it, naming it.

    The run unwinds for a moment after its stop, so the Closing box's
    progress names it by its panel's title and button while the close waits.
    """
    report = _plugins_read('--no-engineering', '--run-at-close', test_plugins=True)
    assert report['stop_told'] == [True]
    assert any('Running Test Panel: Hold' in line for line in report['close_progress']), report[
        'close_progress'
    ]


def test_an_exit_confirmed_over_a_plugin_runs_question_answers_it_nothing_and_stops_the_run():
    """The exit question opens over a run's own question; confirmed, the run is stopped, never answered yes or no."""
    report = _plugins_read('--no-engineering', '--question-at-close', test_plugins=True)
    assert report['question_shown'] is True
    assert report['on_top'] == 'Confirm Exit'
    assert report['answers'] == []
    assert report['run_end'] == 'stopped'


def test_the_stop_sign_is_lit_during_a_panel_run_and_a_press_stops_it():
    """A plugin's panel run lights the window's stop sign, and pressing it stops the run, as its panel's Stop does.

    Pressed in the real window, as a person presses it: the run's stop is
    told it is a Stop, not the close's, and the run ends Stopped.
    """
    report = _plugins_read('--no-engineering', '--stop-sign', test_plugins=True)
    assert report['stop_sign_lit'] is True
    assert report['stop_told'] == [False]
    assert report['run_end'] == 'stopped'


def test_the_closing_box_holds_the_window_until_the_close_ends():
    """While LumaViewPro closes, its Closing box stays and nothing behind it can be pressed, as Kivy's.

    The box holds the whole window, drawn inside it with no title bar, over
    a notice still up, so its Discard is in reach; a
    close event, Escape and a platform quit leave it on the screen, the quit
    recorded and asking nothing more, and a
    press on a panel button behind it reaches nothing; its progress is
    recorded as Kivy's (``CLOSE_PROGRESS``). The close then ends and the
    window exits.
    """
    installation = make_installation(prefix='lvp_qt_close_box_test_')
    try:
        done = installation.run_drive('close_box_drive', timeout_s=300)
        report = drive_report(done, 'CLOSE_BOX_REPORT ')
        assert 'raised' not in report, report
        assert report['box_shown'] is True
        assert report['holds'] is True
        assert report['is_window'] is False
        assert report['over_the_notice'] is True
        assert report['after_window_system_close'] is True
        assert report['after_escape'] is True
        assert report['after_platform_quit'] is True
        assert report['closes_the_quit_asked'] == 1
        assert report['questions_up'] == 0
        assert report['presses_behind_the_box'] == []
        # The close's progress is recorded as Kivy's, its stage the work waited on.
        assert report['close_progress'][:1] == ['Closing LumaViewPro...']
        assert report['exit'] == 0
    finally:
        installation.remove()


def test_the_closing_boxs_discard_drops_a_recordings_owed_frames_through_the_session():
    """A close confirmed while a recording's frames are still owed: the Closing box offers Discard, and its press reaches the API.

    The press is recorded once as the box's answer, as Kivy's popup records
    it, and calls ``discard_pending_video`` once, outside the request door
    the close itself is running in, so nothing refuses it; the close then
    ends and the window exits.
    """
    installation = make_installation(prefix='lvp_qt_close_discard_test_')
    try:
        done = installation.run_drive('close_box_drive', 'discard', timeout_s=300)
        report = drive_report(done, 'CLOSE_BOX_REPORT ')
        assert 'raised' not in report, report
        assert report['recorded'] is True
        assert report['discard_offered'] is True
        assert report['discards'] == [True]
        assert report['responses'].count('Closing=ACTION:Discard Remaining Video Frames') == 1
        assert 'UI:DISCARD_REMAINING_VIDEO' not in report['outcomes']
        assert report['exit'] == 0
    finally:
        installation.remove()


def test_a_close_always_asks_commits_the_typed_protocol_and_stops_on_a_refusal():
    """A close with nothing running or unsaved asks too, and a typed interval is committed before the close asks.

    A second request while the question is up asks nothing more, so one
    Cancel answers it; asked over a notice, the question is on top, and its
    Cancel leaves the notice up. With a protocol unsaved the question names it. A refused interval stops the close and asks nothing; after a press on
    the panel's background, a later input, the close asks Save, Don't Save
    or Cancel: for a protocol with no file, a Save whose Save As is
    cancelled stops it, and Don't Save closes.
    """
    installation = make_installation(prefix='lvp_qt_close_q_test_')
    # No remembered protocol: the panel's has no file, so the close's Save is a Save As.
    settings_path = installation.root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text())
    settings['protocol']['filepath'] = ''
    settings_path.write_text(json.dumps(settings, indent=2))
    try:
        done = installation.run_drive('close_question_drive', timeout_s=300)
        report = drive_report(done, 'CLOSE_QUESTION_REPORT ')
        assert 'raised' not in report, report['raised']
        # The drive's own premise: the interval is the window's focus widget, as a person's typing leaves it.
        assert report['focused'][0] is True

        idle = report['idle']
        assert idle == {
            'questions_up': 1,
            'asked': ['Are you sure you want to exit?'],
            'closing': False,
        }

        valid = report['valid']
        assert valid['period_s'] == 240
        assert valid['questions_up'] == 1
        (words,) = valid['asked']
        assert 'has unsaved changes. Save them before exiting?' in words
        assert valid['closing'] is False
        assert report['focused'] == [True, True, True]

        assert report['refused'] == {'asked': [], 'closing': False}

        # The box leaves the quit key to the platform's menu and keeps every other
        # shortcut. Windows has no quit key: its Alt+F4 is the window's close.
        if sys.platform == 'darwin':
            assert report['quit_keys_kept']['Ctrl+Q'] is False
        assert not any(report['quit_keys_kept'].values())
        assert report['other_key_kept'] is True

        over = report['over_the_notice']
        assert over['on_top'] == 'Confirm Exit'
        assert over['questions_up'] == 1
        assert len(over['asked']) == 1
        assert over['notice_still_up'] is True
        assert over['closing'] is False

        cancelled = report['save_cancelled']
        assert len(cancelled['asked']) == 1
        assert cancelled['save_as'] == ['Save Protocol As']
        assert cancelled['closing'] is False

        after = report['after_background']
        assert len(after['asked']) == 1
        assert after['closing'] is True
        # The answers recorded in Kivy's words, as its confirmation popup records them,
        # with each box and notice the drive dismissed: the start's notice when this PC's
        # reading owed one, and the refusal's box.
        closed_at_start = [f'{heading}=CLOSE' for heading in report.get('start_notices_closed', [])]
        assert report['responses'] == [
            *closed_at_start,
            'Confirm Exit=CANCEL:Cancel',
            'Confirm Exit=CANCEL:Cancel',
            # Asked over the refused interval's box.
            'Confirm Exit=CANCEL:Cancel',
            # The refused interval's box, read and dismissed as a person dismisses it.
            'Protocol Refused=OK',
            'Confirm Exit=CONFIRM:Save',
            "Confirm Exit=CONFIRM:Don't Save",
        ]
        assert report['exit'] == 0
    finally:
        installation.remove()


def test_a_turreted_start_with_the_slot_unknown_asks_nothing_and_opens_the_protocol_once():
    """With the turret in no known slot nothing is owed yet: no box, no notice, and the saved protocol opens once.

    The Session tells the start's answer, None, once; the window settles on it
    and opens the saved protocol, as Kivy's. The failed home is reported as
    itself, never again as an "Objective Unknown" notice.
    """
    installation = make_installation(microscope='LS850T', prefix='lvp_qt_objective_start_')
    # Never confirmed on this install: with the slot unknown, the Session owes nothing yet.
    settings_path = installation.root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text())
    settings['objective_confirmed'] = None
    settings_path.write_text(json.dumps(settings, indent=2))
    try:
        done = installation.run_drive('objective_start_drive', timeout_s=300)
        report = drive_report(done, 'OBJECTIVE_START_REPORT ')
    finally:
        installation.remove()
    assert report['exit'] == 0, report
    assert report['slot'] is None
    assert report['at_start'] == {'questions': 0, 'box': False, 'opened': 1}, report


def test_the_window_opens_maximized_over_kivys_splash_with_its_icon_the_platforms_menus_and_the_banner():
    """As Kivy's window: opened maximized over the splash, unseen until the splash is drawn and never made again (each showed a blank white window on Windows), the Etaluma icon, MB/s on the status line in engineering mode alone, a named hold said there, the plate position under the pointer said there, and while a client holds the scope a banner over the image's top center.

    The system's own parts (title bars, file dialogs) are asked for dark,
    as the window is. No menus, as Kivy has none, except on macOS: Settings... and About in the
    application menu, where a Mac user looks for them.

    Linux differs in two: X11 puts the window on the screen in a later turn
    than Qt asks for it, so its first drawing comes once it is opaque, and a
    display with no desktop theme does not answer for its scheme.
    """
    linux = sys.platform == 'linux'
    installation = make_installation(prefix='lvp_qt_chrome_test_')
    try:
        done = installation.run_drive('window_chrome_drive', timeout_s=300)
        report = drive_report(done, 'WINDOW_CHROME_REPORT ')
    finally:
        installation.remove()
    assert report == {
        'exit': 0,
        'maximized': True,
        'opacity': [1.0, 1.0] if linux else [0.0, 1.0],
        'same_native_window': True,
        'splash_is_kivys': True,
        'menus': (
            ['Settings...:ApplicationSpecificRole', 'About LumaViewPro:AboutRole']
            if sys.platform == 'darwin'
            else []
        ),
        'icon_is_kivys': True,
        'color_scheme': 'Unknown' if linux else 'Dark',
        'hidden_at_start': True,
        'megabytes_shown_off_engineering': False,
        'megabytes_shown_in_engineering': True,
        'hold_named': True,
        'plate_shown': True,
        'shown': True,
        'over_the_image': True,
        'words': 'Under remote control: a test client',
        'top_center': True,
        'image_kept_its_size': True,
        'hidden_after': True,
    }


@pytest.mark.skipif(sys.platform != 'win32', reason="Windows' window order")
def test_the_window_opens_in_front_of_a_program_clicked_while_it_was_starting():
    """In front once, as it opens, and not kept there: the person can still put another program over it."""
    installation = make_installation(prefix='lvp_qt_front_test_')
    try:
        done = installation.run_drive('window_front_drive', timeout_s=300)
        report = drive_report(done, 'WINDOW_FRONT_REPORT ')
    finally:
        installation.remove()
    assert report == {'exit': 0, 'above_the_other_program': True, 'kept_above_every_program': False}


def test_the_window_is_laid_out_as_kivys_image_under_two_fold_tab_panels_and_the_camera_row():
    """The image fills the client area; Kivy's left sections in Kivy's order, the plate map in the open one; both tabs fold."""
    installation = make_installation(prefix='lvp_qt_layout_test_')
    try:
        done = installation.run_drive('window_layout_drive', timeout_s=300)
        report = drive_report(done, 'WINDOW_LAYOUT_REPORT ')
        interactions = (installation.log_dir / 'gui_interactions.log').read_text()
    finally:
        installation.remove()
    assert report == {
        'exit': 0,
        'docks': 0,
        'window_menu': False,
        'image_fills': True,
        'sections': [
            'Microscope Settings',
            'Objective Control',
            'XY Stage Control',
            'Protocol',
            'Post Processing',
            'Session',
        ],
        'open_section': 'Microscope Settings',
        'left_at_start': [0, 300, True],
        'right_at_start': [True, 300],
        'camera_row': True,
        'map_shown_at_start': False,
        'map_in_xy': True,
        'map_in_protocol': True,
        'left_folded': True,
        'right_folded': True,
        'right_opened_by_the_app': True,
        'unfolded': True,
    }
    # Recorded under Kivy's names: the sections opened, and each press of a panel's tab;
    # the app's open of the right panel is not a press.
    for record in ('SETTINGS_SECTION', 'XY_STAGE', 'PROTOCOL'):
        assert record in interactions
    assert interactions.count('MOTION_SETTINGS_PANEL') == 2
    assert interactions.count('IMAGE_SETTINGS_PANEL') == 1


def test_the_window_is_drawn_in_kivys_colours_whatever_the_platforms_theme():
    """The side panels are Kivy's dark grey and the section headers the window's own, on any platform, in light mode too.

    The platform's own palette is light on Windows and on macOS in light
    mode, where the panels came out white and the headings tinted for a dark
    panel all but vanished; the window states its colours itself. An open
    section header is Kivy's blue; a closed one a dark grey, well apart from
    a button's slate, so a header is not read as a button. The right panel's
    channel bars are section bars of the same look, square and as tall, and
    each side's bars stand the same room apart, the panel's own grey between
    them, not what lies under the panel. A drop-down's open
    list is white words on Kivy's option grey in every left section, a framed
    one too: under a section's stylesheet a palette set on the list was put
    back, and the list's words were black on the dark panel.
    """
    installation = make_installation(prefix='lvp_qt_colours_test_')
    try:
        done = installation.run_drive('window_colours_drive', timeout_s=300)
        report = drive_report(done, 'WINDOW_COLOURS_REPORT ')
    finally:
        installation.remove()
    open_lists = report.pop('open_lists')
    heights = report.pop('bar_heights')
    assert heights['right'] == heights['left'], heights
    assert report == {
        'exit': 0,
        'left_section': [29, 29, 29],
        'right_panel': [29, 29, 29],
        'open_bar': [50, 164, 206],
        'closed_bar': [60, 60, 60],
        'open_channel_bar': [50, 164, 206],
        'closed_channel_bar': [60, 60, 60],
        'closed_channel_corner': [60, 60, 60],
        'left_gap': {'px': 4, 'colour': [29, 29, 29]},
        'right_gap': {'px': 4, 'colour': [29, 29, 29]},
    }
    # Microscope Settings' drop-downs sit in framed sections, each with a stylesheet of its own.
    assert sum(entry['section'] == 'Microscope Settings' for entry in open_lists) >= 2, open_lists
    unreadable = [
        entry
        for entry in open_lists
        # White words whose thin strokes the platform blends into the ground at
        # their edges, each colour by its own amount on Windows.
        if not entry['shown'] or entry['ground'] != [88, 88, 88] or min(entry['words']) < 200
    ]
    assert not unreadable, unreadable


def _run_start_fails_drive(*flags: str) -> dict:
    """Run ``qt.tests.start_fails_drive`` with ``flags`` in an installation of its own; its report."""
    installation = make_installation(prefix='lvp_qt_start_fails_test_')
    try:
        done = installation.run_drive('start_fails_drive', *flags, timeout_s=300)
        return drive_report(done, 'START_FAILS_REPORT ')
    finally:
        installation.remove()


def test_a_start_that_fails_after_the_scope_is_up_closes_the_session_before_the_window_and_the_lock_go():
    """A raise on the UI thread before the start finished ends the window, and the session is closed first.

    The session's shutdown (settings saved, LEDs off, the scope disconnected)
    runs before the window is deleted and before the instance lock is
    released, so no frame reaches a deleted live view; the exit code is the
    failed start's.
    """
    report = _run_start_fails_drive()
    assert report['exit'] == 1
    assert report['events'] == ['shutdown', 'disposed', 'lock released']
    assert report['deleted_source'] == []


def test_a_shutdown_that_raises_at_a_failed_start_still_lets_go_of_the_window_and_the_lock():
    """The session's shutdown raising after a failed start is reported, and the window and the lock still go."""
    report = _run_start_fails_drive('--shutdown-raises')
    assert report['exit'] == 1
    assert report['events'] == ['shutdown', 'disposed', 'lock released']


def _run_failed_start_box_drive(installation, *flags: str) -> tuple[dict, list[str]]:
    """The report of ``qt.tests.failed_start_box_drive`` run with ``flags``, and the log's crash records."""
    done = installation.run_drive('failed_start_box_drive', *flags, timeout_s=120)
    log = (installation.log_dir / 'lumaviewpro.log').read_text()
    crashes = [line for line in log.splitlines() if 'CRASH - Uncaught Exception' in line]
    return drive_report(done, 'FAILED_START_BOX_REPORT '), crashes


def test_a_start_that_fails_in_bring_up_says_why_in_a_box_that_waits_for_the_person():
    """A damaged data file: the failure's own title and words stay up until OK, the window and the lock already gone.

    A raise while the box is up is recorded and leaves it up; the exit code
    is the failed start's.
    """
    installation = make_installation(prefix='lvp_qt_failed_start_box_test_')
    try:
        (installation.root / 'data' / 'objectives.json').write_text('{')
        report, crashes = _run_failed_start_box_drive(installation)
        interactions = (installation.log_dir / 'gui_interactions.log').read_text().splitlines()
    finally:
        installation.remove()
    (box,) = report['boxes']
    assert box['heading'] == 'Installation File Unusable'
    assert 'objectives.json' in box['body']
    # The support record names the box as opened and as answered, last of all.
    opened, answered = interactions[-2:]
    assert 'Installation File Unusable' in opened and 'objectives.json' in opened
    assert 'POPUP_RESPONSE OK | Installation File Unusable' in answered
    assert report['still_up'] is True
    assert report['order'] == ['disposed', 'lock released', 'box']
    assert report['exit'] == 1
    assert len(crashes) == 2, crashes


def test_a_raise_while_the_window_is_built_is_told_once_the_scope_is_closed():
    """A raise with no words for a person opens the box too, and nothing of the half-built window runs behind it.

    The session is closed first. The two crash records are the failure and
    the raise made with the box up: a piece of the window still to be built
    would add its own as it met the deleted window.
    """
    installation = make_installation(prefix='lvp_qt_failed_build_box_test_')
    try:
        report, crashes = _run_failed_start_box_drive(installation, '--raise-while-building')
    finally:
        installation.remove()
    (box,) = report['boxes']
    assert box['heading'] == 'LumaViewPro Could Not Start'
    assert box['body'] and 'the drive raised' not in box['body']
    assert report['still_up'] is True
    assert report['order'] == ['shutdown', 'disposed', 'lock released', 'box']
    assert report['exit'] == 1
    assert len(crashes) == 2, crashes


def test_a_close_asked_during_bring_up_shows_bring_ups_step_in_the_closing_box():
    """A person closes while the scope comes up: the Closing box names what bring-up is doing, and follows it.

    Kivy's words while a close waits for bring-up are "Closing LumaViewPro
    once the scope is up." and the bring-up view's step under them, set
    again at each step (``_closing_once_up``); the close ends once the
    scope is up.
    """
    installation = make_installation(prefix='lvp_qt_close_during_bring_up_test_')
    try:
        done = installation.run_drive('close_during_bring_up_drive', timeout_s=300)
        report = drive_report(done, 'CLOSE_DURING_BRING_UP_REPORT ')
    finally:
        installation.remove()
    waiting, after = report['step_while_waiting'], report['step_after_next_step']
    assert waiting and after and waiting != after
    assert report['words_while_waiting'] == f'Closing LumaViewPro once the scope is up.\n{waiting}'
    assert report['words_after_next_step'] == f'Closing LumaViewPro once the scope is up.\n{after}'
    assert report['exit'] == 0


def test_a_close_asked_while_a_plugin_loads_is_answered_while_it_loads():
    """The window draws and answers while its plugins load, however long one takes, and the close unloads them."""
    installation = make_installation(prefix='lvp_qt_close_during_plugin_load_test_')
    try:
        done = installation.run_drive('close_during_plugin_load_drive', timeout_s=300)
        report = drive_report(done, 'CLOSE_DURING_PLUGIN_LOAD_REPORT ')
    finally:
        installation.remove()
    assert report['answered_while_loading'] is True, report
    assert report['words'] == 'Closing LumaViewPro once the scope is up.\nLoading the plugins'
    assert report['unregistered'] == 1
    assert report['exit'] == 0


def _fit_in_turns(mode: str) -> dict:
    installation = make_installation(prefix='lvp_qt_fit_in_turns_test_')
    try:
        done = installation.run_drive('fit_in_turns_drive', mode, timeout_s=300)
        return drive_report(done, 'FIT_IN_TURNS_REPORT ')
    finally:
        installation.remove()


def test_the_window_answers_between_the_panels_it_builds_and_shows_no_tool_before_the_last():
    """Each panel is built in a turn of its own, off the screen; the tools show once the startup motion holds the scope.

    A tool pressed before then could take the scope first, and the startup
    motion, refused, would end the program.
    """
    report = _fit_in_turns('--start')
    built = report['built_when_answered']
    assert built == list(range(1, len(built) + 1)) and len(built) > 1, report
    assert set(report['on_screen_when_answered']) == {0}, report
    assert report['locked_when_shown'] == [True, True], report
    assert report['on_screen_once_started'] > 0
    assert report['listened'] > 0
    assert report['listening_at_shutdown'] == []
    assert report['shutdowns'] == 1
    assert report['exit'] == 0


def test_a_close_asked_while_the_panels_are_built_closes_then_and_leaves_nothing_listening():
    """The close runs in place of the next panel, the session closed once, no listener of the window's left on it."""
    report = _fit_in_turns('--close')
    assert report['built_when_answered'] == [1, 2, 3], report
    # The scope is up, so the box does not say the close waits for it.
    assert report['words'] == ['Closing LumaViewPro...']
    assert report['listening_at_shutdown'] == []
    assert report['shutdowns'] == 1
    assert report['exit'] == 0


def test_a_quit_while_the_panels_are_built_closes_the_session_and_leaves_nothing_listening():
    """The event loop ended part-way through the build: the session is closed once, after the window's listeners are gone."""
    report = _fit_in_turns('--quit')
    assert report['built_when_answered'] == [1, 2, 3], report
    assert report['listening_at_shutdown'] == []
    assert report['shutdowns'] == 1
    assert report['exit'] == 0


def _close_again(mode: str) -> dict:
    installation = make_installation(prefix='lvp_qt_close_again_test_')
    try:
        done = installation.run_drive('close_again_drive', mode, timeout_s=300)
        return drive_report(done, 'CLOSE_AGAIN_REPORT ')
    finally:
        installation.remove()


def test_quit_and_repair_ends_the_loop_with_no_question_and_the_session_closed_after_it():
    """Quit and repair on an unreadable settings file exits as Kivy's: no Confirm Exit, no Closing box, the session closed."""
    report = _close_again('--quit-and-repair')
    assert report['asked'] == 1
    assert report['boxes_after_the_answer'] == []
    assert report['shutdowns'] == ['closed']
    assert report['exit'] == 0


def test_a_close_that_raised_part_way_is_run_again_after_the_loop():
    """The window's close raised before it closed the session: after the loop the session is closed, as Kivy's on_stop."""
    report = _close_again('--close-raises')
    assert report['shutdowns'] == ['raised', 'closed']
    assert report['exit'] == 0


def test_a_loop_that_ends_during_bring_up_stops_it_rather_than_waiting_it_out():
    """The event loop ended while the scope comes up: bring-up is asked to stop, settles stopped, and nothing starts.

    The host's close after the loop (``close_what_no_close_closed``) has a
    deadline when the platform ends the loop, so it stops bring-up at its
    next step instead of waiting for the scope, which a held bring-up would
    otherwise make it wait out.
    """
    installation = make_installation(prefix='lvp_qt_quit_during_bring_up_test_')
    try:
        done = installation.run_drive('quit_during_bring_up_drive', timeout_s=300)
        report = drive_report(done, 'QUIT_DURING_BRING_UP_REPORT ')
    finally:
        installation.remove()
    assert report == {
        'exit': 0,
        'stop_asked': True,
        'bring_up_ended_with': 'CancelledError',
        'started': False,
    }, report


def _run_rest_beside_drive(installation, port: int) -> dict:
    """Turn REST on at ``port`` in ``installation``'s settings, run ``rest_beside_drive`` there and return its report."""
    settings_path = installation.root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text())
    settings['rest_api']['enabled'] = True
    settings['rest_api']['port'] = port
    settings_path.write_text(json.dumps(settings, indent=2))
    done = installation.run_drive('rest_beside_drive', timeout_s=300)
    return drive_report(done, 'REST_BESIDE_REPORT ')


def test_with_rest_on_a_client_reaches_the_scope_beside_the_window_and_the_close_ends_the_server():
    """``rest_api.enabled`` true serves the session beside the Qt window, as beside Kivy's.

    A client's status call is answered while the window is up, Advanced
    Settings names where it is served, and the window's close closes the
    session and the server with it: the port takes no connection after.
    """
    import socket

    with socket.create_server(('127.0.0.1', 0)) as probe:
        port = probe.getsockname()[1]
    installation = make_installation(prefix='lvp_qt_rest_test_')
    try:
        report = _run_rest_beside_drive(installation, port)
    finally:
        installation.remove()
    assert report.get('raised') is None, report
    assert report['exit'] == 0
    assert report['status_code'] == 200, report
    assert report['advanced_line'].startswith(f'REST server: Serving 127.0.0.1:{port}'), report
    assert report['posts'] == []
    assert report['lifecycle'] == 'closed'
    assert report['port_after_close'] == 'refuses'


def test_with_rest_on_a_port_already_taken_is_shown_once_and_the_window_runs_without_a_server():
    """A REST start the port refuses is reported once, where the start is, and the window runs and closes without a server.

    Advanced Settings says it was not started and why, in the system's own
    words; the close closes the session directly.
    """
    import socket

    installation = make_installation(prefix='lvp_qt_rest_taken_test_')
    try:
        with socket.create_server(('127.0.0.1', 0)) as taken:
            report = _run_rest_beside_drive(installation, taken.getsockname()[1])
    finally:
        installation.remove()
    assert report.get('raised') is None, report
    assert report['exit'] == 0
    assert report['posts'] == [{'shown': True}]
    assert report['advanced_line'].startswith('REST server: Not started ('), report
    assert 'status_code' not in report
    assert report['lifecycle'] == 'closed'
