# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt host: it brings a simulated scope up, draws the camera's frames, and closes, in an installation of its own.

Each window runs as its own process from a folder ``qt.testing`` builds, so
its settings, live folder, logs and lock port are its own: the folder is the
isolation under test as much as the window is. The window needs a display
(the native platform); it closes itself (``--quit-after``).
"""

import concurrent.futures
import json

import pytest

from qt.testing import make_installation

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
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_close_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.close_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'CLOSE_DRIVE_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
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


def _install_the_mount_plugin(root) -> None:
    (root / 'qt_test_mount_plugin.py').write_text(_MOUNT_PLUGIN, encoding='utf-8')
    info = root / 'qt_test_mount_plugin-1.0.0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text(
        'Metadata-Version: 2.1\nName: qt-test-mount-plugin\nVersion: 1.0.0\n', encoding='utf-8'
    )
    (info / 'entry_points.txt').write_text(
        '[lvp.plugins]\nqt_test_mount_plugin = qt_test_mount_plugin\n', encoding='utf-8'
    )


def _plugins_read(*flags: str, mount_plugin: bool = False) -> dict:
    """Start the window with ``flags``; the plugins its session loaded, its engineering mode and its warnings at the start's end.

    ``mount_plugin`` installs a plugin that registers a panel at the Kivy
    window's mount first.
    """
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_plugins_test_')
    try:
        if mount_plugin:
            _install_the_mount_plugin(installation.root)
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.plugins_drive', *flags],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'PLUGINS_DRIVE_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
        assert report['exit'] == 0, report
        return report
    finally:
        installation.remove()


@pytest.fixture(scope='module')
def left_out() -> dict:
    """One ``--no-engineering`` start, with the mount plugin installed: what two tests read, for one window's start."""
    return _plugins_read('--no-engineering', mount_plugin=True)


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
        'left_sidebar.accordion; this window attaches no plugin panel, so it is not shown.'
    ]


def test_the_closing_box_holds_the_window_until_the_close_ends():
    """While LumaViewPro closes, its Closing box stays and nothing behind it can be pressed, as Kivy's.

    The box holds the whole window, drawn inside it with no title bar; a
    close event, Escape and a platform quit leave it on the screen, and a
    press on a panel button behind it reaches nothing; its progress is
    recorded as Kivy's (``CLOSE_PROGRESS``). The close then ends and the
    window exits.
    """
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_close_box_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.close_box_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'CLOSE_BOX_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
        assert 'raised' not in report, report
        assert report['box_shown'] is True
        assert report['holds'] is True
        assert report['is_window'] is False
        assert report['after_window_system_close'] is True
        assert report['after_escape'] is True
        assert report['after_platform_quit'] is True
        assert report['presses_behind_the_box'] == []
        # The close's progress is recorded as Kivy's, its stage the work waited on.
        assert report['close_progress'][:1] == ['Closing LumaViewPro...']
        assert report['exit'] == 0
    finally:
        installation.remove()


def test_a_close_commits_the_typed_protocol_stops_on_a_refusal_and_names_unsaved_changes():
    """A typed interval is committed before the close asks, and the question names the unsaved protocol.

    A refused interval stops the close and asks nothing; after a press on
    the panel's background, a later input, the close asks Save, Don't Save
    or Cancel: for a protocol with no file, a Save whose Save As is
    cancelled stops it, and Don't Save closes.
    """
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_close_q_test_')
    # No remembered protocol: the panel's has no file, so the close's Save is a Save As.
    settings_path = installation.root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text())
    settings['protocol']['filepath'] = ''
    settings_path.write_text(json.dumps(settings, indent=2))
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.close_question_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'CLOSE_QUESTION_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
        assert 'raised' not in report, report['raised']
        # The drive's own premise: the interval is the window's focus widget, as a person's typing leaves it.
        assert report['focused'][0] is True

        valid = report['valid']
        assert valid['period_s'] == 240
        (words,) = valid['asked']
        assert 'has changes that are not saved.\n\nSave them before exiting?' in words
        assert valid['closing'] is False
        assert report['focused'] == [True, True, True]

        assert report['refused'] == {'asked': [], 'closing': False}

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
    import os
    import subprocess
    import sys

    installation = make_installation(microscope='LS850T', prefix='lvp_qt_objective_start_')
    # Never confirmed on this install: with the slot unknown, the Session owes nothing yet.
    settings_path = installation.root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text())
    settings['objective_confirmed'] = None
    settings_path.write_text(json.dumps(settings, indent=2))
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.objective_start_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'OBJECTIVE_START_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
    finally:
        installation.remove()
    assert report['exit'] == 0, report
    assert report['slot'] is None
    assert report['at_start'] == {'questions': 0, 'box': False, 'opened': 1}, report


def test_the_window_opens_maximized_over_kivys_splash_with_its_icon_the_platforms_menus_and_the_banner():
    """As Kivy's window: opened maximized over the splash, the Etaluma icon, MB/s on the status line in engineering mode alone, a named hold said there, the plate position under the pointer said there, and while a client holds the scope a banner over the image's top center.

    The system's own parts (title bars, file dialogs) are asked for dark,
    as the window is. No menus, as Kivy has none, except on macOS: Settings... and About in the
    application menu, where a Mac user looks for them.
    """
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_chrome_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.window_chrome_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'WINDOW_CHROME_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
    finally:
        installation.remove()
    assert report == {
        'exit': 0,
        'maximized': True,
        'splash_is_kivys': True,
        'menus': (
            ['Settings...:ApplicationSpecificRole', 'About LumaViewPro:AboutRole']
            if sys.platform == 'darwin'
            else []
        ),
        'icon_is_kivys': True,
        'color_scheme': 'Dark',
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


def test_the_window_is_laid_out_as_kivys_image_under_two_fold_tab_panels_and_the_camera_row():
    """The image fills the client area; Kivy's left sections in Kivy's order, the plate map in the open one; both tabs fold."""
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_layout_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.window_layout_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'WINDOW_LAYOUT_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
        interactions = (installation.log_dir / 'gui_interactions.log').read_text()
    finally:
        installation.remove()
    assert report == {
        'exit': 0,
        'docks': 0,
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
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_colours_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.window_colours_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'WINDOW_COLOURS_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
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
        if not entry['shown'] or entry['ground'] != [88, 88, 88] or min(entry['words']) < 230
    ]
    assert not unreadable, unreadable


def _run_start_fails_drive(*flags: str) -> dict:
    """Run ``qt.tests.start_fails_drive`` with ``flags`` in an installation of its own; its report."""
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_start_fails_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.start_fails_drive', *flags],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'START_FAILS_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        return json.loads(line[len(mark) :])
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


def test_a_close_asked_during_bring_up_shows_bring_ups_step_in_the_closing_box():
    """A person closes while the scope comes up: the Closing box names what bring-up is doing, and follows it.

    Kivy's words while a close waits for bring-up are "Closing LumaViewPro
    once the scope is up." and the bring-up view's step under them, set
    again at each step (``_closing_once_up``); the close ends once the
    scope is up.
    """
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_close_during_bring_up_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.close_during_bring_up_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'CLOSE_DURING_BRING_UP_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
    finally:
        installation.remove()
    waiting, after = report['step_while_waiting'], report['step_after_next_step']
    assert waiting and after and waiting != after
    assert report['words_while_waiting'] == f'Closing LumaViewPro once the scope is up.\n{waiting}'
    assert report['words_after_next_step'] == f'Closing LumaViewPro once the scope is up.\n{after}'
    assert report['exit'] == 0


def _close_again(mode: str) -> dict:
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_close_again_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.close_again_drive', mode],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'CLOSE_AGAIN_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        return json.loads(line[len(mark) :])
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
    import os
    import subprocess
    import sys

    installation = make_installation(prefix='lvp_qt_quit_during_bring_up_test_')
    try:
        environment = dict(os.environ)
        environment.pop('PYTHONPATH', None)
        done = subprocess.run(
            [sys.executable, '-m', 'qt.tests.quit_during_bring_up_drive'],
            cwd=installation.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-4000:]
        mark = 'QUIT_DURING_BRING_UP_REPORT '
        line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
        report = json.loads(line[len(mark) :])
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
    import os
    import subprocess
    import sys

    settings_path = installation.root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text())
    settings['rest_api']['enabled'] = True
    settings['rest_api']['port'] = port
    settings_path.write_text(json.dumps(settings, indent=2))
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    done = subprocess.run(
        [sys.executable, '-m', 'qt.tests.rest_beside_drive'],
        cwd=installation.root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    mark = 'REST_BESIDE_REPORT '
    line = next(line for line in done.stdout.splitlines() if line.startswith(mark))
    return json.loads(line[len(mark) :])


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
