# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The api_examples do what they say AND they go through the Session.

Each example is a task a reader copies: its test runs it and asserts what
the task leaves -- the file, the record, the outcome -- and runs its REST
twin, ``<name>.sh``, under bash against a simulated server and asserts the
same.
An example that only had to run raised nothing while it saved a saturated
frame, so ran-without-raising is not a test of one.

And it goes through the Session. Every example ran green here for months
while three of the four built a
bare ``Lumascope(simulate=True)`` and never touched ``ScopeSession`` --
the layer an L2 caller is required to come through. A smoke test that
only asks "did it run" cannot see that, so the second property asks what
the example DEMONSTRATES, by resolving the call against the live class
rather than matching text. A ban on a spelling would be fooled by an
alias import and would mis-fire on the first real-hardware example.

Each example is the SAME code path both ways. In-suite, the conftest's
heavy-dep mocks serve the imports and the installation each test runs from
holds the fast tier's settings; standalone, the real installed deps and the
user's settings do. The subprocess witness proves the standalone form still works
outside the suite's mock environment; one witness suffices because the
import environment is the only thing that differs between the two forms.

Per-example wall time is budgeted (each builds a full simulate-mode
scope; see PERFORMANCE_BUDGETS.md `api_example_runtime_s`) -- the
budget is enforced by review of suite timings, not a per-test timer,
so a slow CI box cannot flake the suite on wall clock.
"""

import ast
import inspect
import itertools
import json
import os
import pathlib
import runpy
import shutil
import socket
import subprocess
import sys
import threading

import pytest
from tests.ast_seams import REPO_ROOT, tracked_files
from tests.bench_results import launched_from, linked_checkout
from tests.case_walk import failing_cases
from tests.installation_fixtures import an_installation_holding
from tests.settings_fixtures import complete_settings

EXAMPLES_DIR = REPO_ROOT / 'docs' / 'api_examples'
# Derived from the directory, never hand-listed: a roster has to be
# remembered, and the example someone forgets to add is exactly the one
# nobody checked. A new file under api_examples/ is covered the day it
# lands.
EXAMPLES = sorted(
    pathlib.PurePath(rel).stem for rel in tracked_files(('docs/api_examples',), '*.py')
)
# Every Python file a reader copies, at any depth, as its path under the
# folder: what the static checks read. EXAMPLES are the scripts directly in
# the folder, which the run tests run and wait on; a program in a subfolder
# (the tutorial's plugin package, a window) never ends as a script does,
# and is read, never run, here.
PROGRAMS = [
    pathlib.PurePosixPath(rel).relative_to('docs/api_examples').as_posix()
    for rel in tracked_files(('docs/api_examples',), '**/*.py')
]

_SENTINEL = object()


@pytest.fixture
def microscope():
    """The model the installation declares: the shipped template's, unless a test names another."""
    return 'LS850'


@pytest.fixture
def simulator_tier():
    """The simulator's tier: the fast one, unless a test needs a board's firmware (a home that fails)."""
    return 'fast'


@pytest.fixture(autouse=True)
def prepared_settings(tmp_path, monkeypatch, microscope, simulator_tier):
    """The settings an example reads, for the test's length.

    An example reads ``load_user_settings('.')``, the installation it is run
    from, and the checkout's own ``data/current.json`` is gitignored and
    per-machine. So each test runs from an installation of its own holding
    them: the shipped template on the fast tier, the live folder in the
    test's own directory. A shipped script carries no test-only parameter,
    and what it saves is the test's to read.

    They are a new install's, as the reader's first run is: nobody has told
    the scope which objective is mounted, so each example, and each twin
    through ``served``, answers that itself or is refused.
    """
    settings = complete_settings(
        live_folder=str(tmp_path / 'live'),
        objective_confirmed=None,
        microscope=microscope,
        simulator_tier=simulator_tier,
    )
    monkeypatch.chdir(an_installation_holding(tmp_path / 'run_from', settings))
    return settings


def _run_example(name):
    """What the example's ``main()`` returns, run as its ``__main__`` would run it."""
    return runpy.run_path(str(EXAMPLES_DIR / f'{name}.py'))['main']()


@pytest.fixture
def served(prepared_settings, tmp_path):
    """Runs an example's REST twin under bash on a simulated server; answers its client and its folder.

    The server is the one the README starts, ``python -m lumascope.rest
    --simulate --installation <a copy of data/>``: a session brought up as that
    command brings it up, on the test's installation -- the shipped data and a
    new install's settings -- its startup motion run, served by the one
    builder on a port the system found free. The twin runs as a reader runs
    it, ``bash <twin>`` in a folder of its own with ``LVP_PORT`` naming the
    port, and exits 0: each of its curls ends the script on an answer it did
    not expect, and each refusal it shows on purpose is checked to be that
    refusal; it leaves no handle held. What it downloads is in the folder
    answered.
    """
    import httpx

    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.server import build_server

    missing = [tool for tool in ('bash', 'curl', 'jq') if shutil.which(tool) is None]
    if missing:
        pytest.skip(f'the REST twins run under bash with curl and jq; not installed: {missing}')
    # The installation prepared_settings made and runs the test from.
    installation = pathlib.Path.cwd()
    with socket.create_server(('127.0.0.1', 0)) as probe:
        port = probe.getsockname()[1]
    settings_file = ScopeSession.user_settings_file(installation)
    current = json.loads(pathlib.Path(settings_file).read_text(encoding='utf-8'))
    current['rest_api'] = {
        'enabled': True,
        'address': '127.0.0.1',
        'port': port,
        'allowed_clients': [],
    }
    pathlib.Path(settings_file).write_text(json.dumps(current), encoding='utf-8')
    session = ScopeSession.create(
        ScopeSession.load_user_settings(str(installation)),
        installation_path=str(installation),
        simulate=True,
        settings_file=settings_file,
    )
    server = build_server(session, shut_down=session.shutdown)
    thread = threading.Thread(target=server.run)
    try:
        # The startup motion first, as the command runs it before it serves.
        session.startup_motion()
        thread.start()
        while not server.serving:
            assert thread.is_alive(), 'the server ended before it served'
            thread.join(0.01)
        folder = tmp_path / 'twin'
        folder.mkdir()

        def run_twin(name):
            path = EXAMPLES_DIR / f'{name}.sh'
            ran = subprocess.run(
                ['bash', str(path)],
                cwd=folder,
                env={**os.environ, 'LVP_PORT': str(port)},
                capture_output=True,
                text=True,
                timeout=180,
            )
            assert ran.returncode == 0, (
                f'{path.name} exited {ran.returncode}: an answer it did not expect.\n'
                f'stdout tail:\n{ran.stdout[-2000:]}\nstderr tail:\n{ran.stderr[-2000:]}'
            )
            # The server holds a handle until a client forgets it, so a twin
            # run over and over would reach the handle limit.
            assert client.get('/api/v1/handles').json() == [], f'{path.name} left handles held'
            return client, folder

        with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=60) as client:
            yield run_twin
    finally:
        if not server.close():
            # It stopped before it served, so the session is the test's to close.
            session.shutdown()
        if thread.ident is not None:
            thread.join(60)
            assert not thread.is_alive()


def _jobs_of(client, member):
    """The served session's jobs of the member named ``member``, oldest first."""
    return [
        job
        for job in reversed(client.get('/api/v1/jobs').json())
        if job['member'].rsplit('/', 1)[-1] == member
    ]


def _files_job(client, run_job):
    """The files job of ``run_job``, read once it has ended."""
    return client.get(f'/api/v1/jobs/{run_job["files"]["id"]}').json()


def test_every_example_has_its_twin_and_its_outcome_tests():
    """An example and its REST twin are each run by a test of what it leaves.

    A twin's test runs it under bash through ``served``, which fails it on
    any exit but 0, so every twin is run.
    """
    tests = [t for t in globals() if t.startswith('test_')]
    for name in EXAMPLES:
        assert (EXAMPLES_DIR / f'{name}.sh').is_file(), f'{name}.py has no REST twin {name}.sh'
        over_rest = f'test_{name}_over_rest_'
        assert any(t.startswith(f'test_{name}_') and not t.startswith(over_rest) for t in tests), (
            f'{name}.py has no test_{name}_... asserting what it leaves'
        )
        assert any(t.startswith(over_rest) for t in tests), (
            f'{name}.sh has no {over_rest}... running it and asserting what it leaves'
        )


def _full_scale(bits):
    return (1 << bits) - 1


def test_first_still_saves_a_lit_unsaturated_still_and_its_record():
    from _lumascope.modules.image_utils import read_file_record

    still = _run_example('first_still')
    assert (still.channel, still.well_label) == ('BF', 'B2')
    assert still.record.held_channel == 'BF'
    assert still.record.dark is False
    assert still.statistics.maximum < _full_scale(still.significant_bits)
    record = read_file_record(still.file)
    assert (record['channel'], record['illumination_ma'], record['dark']) == ('BF', 5.0, False)


@pytest.mark.slow
def test_first_still_over_rest_saves_the_same_still(served):
    from _lumascope.modules.image_utils import read_file_record

    client, folder = served('first_still')
    [job] = _jobs_of(client, 'start_save_still')
    still = job['result'][0]
    assert (still['channel'], still['well_label']) == ('BF', 'B2')
    assert still['record']['dark'] is False
    assert still['statistics']['maximum'] < _full_scale(still['significant_bits'])
    record = read_file_record(folder / 'still.tiff')
    assert (record['channel'], record['illumination_ma'], record['dark']) == ('BF', 5.0, False)


@pytest.mark.parametrize('microscope', ['LS820'])
def test_first_still_on_a_scope_with_no_stage_saves_its_still_where_it_is(microscope):
    """An LS820 has focus alone: the example asks the scope, moves to no well, and saves."""
    still = _run_example('first_still')
    assert still.channel == 'BF'
    assert still.record.dark is False
    assert still.statistics.maximum < _full_scale(still.significant_bits)


@pytest.mark.parametrize('microscope', ['LS820'])
def test_first_still_over_rest_on_a_scope_with_no_stage_saves_its_still_where_it_is(
    served, microscope
):
    """The twin asks the scope too: it exits 0, having moved to no well, with its still saved and downloaded."""
    client, folder = served('first_still')
    [job] = _jobs_of(client, 'start_save_still')
    still = job['result'][0]
    assert still['channel'] == 'BF'
    assert still['record']['dark'] is False
    assert (folder / 'still.tiff').is_file()


@pytest.mark.slow
def test_first_still_standalone_subprocess(tmp_path):
    """The one standalone witness: the example runs in its own interpreter,
    outside the suite's mock environment, against the real installed deps.

    It runs from a fresh installation of its own, the shipped ``data/`` and
    no user ``current.json``, as a reader runs it from theirs: the still it
    saves lands in that installation's live folder, never in the one a
    developer's ``current.json`` names.
    """
    installation = tmp_path / 'installation'
    shutil.copytree(
        EXAMPLES_DIR.parents[1] / 'data',
        installation / 'data',
        ignore=shutil.ignore_patterns('current.json'),
    )
    # Its package imported through a folder of links into the checkout, so
    # the log its session starts is that folder's, never the checkout's.
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / 'first_still.py')],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=installation,
        env=launched_from(linked_checkout(tmp_path)),
    )
    assert proc.returncode == 0, f'stderr tail: {proc.stderr[-2000:]}'
    assert len(list((installation / 'capture').rglob('*.tiff'))) == 1


# What channel_settings asks of each still, in both its forms: the channel
# it is named for, the channel the camera held, the current of each LED lit,
# the exposure and the gain.
_CHANNEL_STILLS = (
    ('BF', 'BF', [5.0], 2.0, 1.0),
    ('Ex488', 'Ex488', [300.0], 100.0, 10.0),
    ('BF', None, [5.0], 1.5, 3.0),
)


def _lit_and_unsaturated(dark, maximum, bits):
    return dark is False and maximum < _full_scale(bits)


def test_channel_settings_takes_each_still_with_the_settings_it_wrote():
    stored, raw = _run_example('channel_settings')
    stills = [stored['BF'], stored['Ex488'], raw]
    assert [
        (
            s.channel,
            s.record.held_channel,
            list(s.record.illumination_by_address_ma.values()),
            s.record.exposure_ms,
            s.record.gain_db,
        )
        for s in stills
    ] == list(_CHANNEL_STILLS)
    for s in stills:
        assert _lit_and_unsaturated(s.record.dark, s.statistics.maximum, s.significant_bits), s


@pytest.mark.slow
def test_channel_settings_over_rest_takes_the_same_stills(served):
    client, _ = served('channel_settings')
    stills = [job['result'][0] for job in _jobs_of(client, 'start_save_still')]
    assert [
        (
            s['channel'],
            s['record']['held_channel'],
            list(s['record']['illumination_by_address_ma'].values()),
            s['record']['exposure_ms'],
            s['record']['gain_db'],
        )
        for s in stills
    ] == list(_CHANNEL_STILLS)
    for s in stills:
        assert _lit_and_unsaturated(
            s['record']['dark'], s['statistics']['maximum'], s['significant_bits']
        ), s


def test_scan_completes_and_keeps_an_image_of_each_well():
    from _lumascope.modules.image_utils import read_file_record
    from _lumascope.modules.run_outcome import FilesOutcome, RunStatus

    outcome, files, run_dir = _run_example('scan')
    assert outcome.status is RunStatus.COMPLETED, outcome.message
    assert (outcome.captures.asked, outcome.captures.captured) == (2, 2)
    assert (files.status, files.written) == (FilesOutcome.WRITTEN, 2)
    records = [read_file_record(p) for p in sorted(run_dir.glob('*.tiff'))]
    assert [(r['channel'], r['labware']['well_label'], r['dark']) for r in records] == [
        ('BF', 'B2', False),
        ('BF', 'B3', False),
    ]


@pytest.mark.slow
def test_scan_over_rest_completes_and_keeps_its_images(served):
    from _lumascope.modules.image_utils import read_file_record

    client, folder = served('scan')
    [job] = _jobs_of(client, 'start_single_scan')
    assert job['result']['status'] == 'completed', job
    assert (job['result']['captures']['asked'], job['result']['captures']['captured']) == (2, 2)
    files = _files_job(client, job)
    assert files['status'] == 'completed', files
    assert (files['result']['status'], files['result']['written']) == ('written', 2)
    record = read_file_record(folder / 'first.tiff')
    assert (record['channel'], record['labware']['well_label'], record['dark']) == (
        'BF',
        'B2',
        False,
    )


@pytest.mark.slow
@pytest.mark.parametrize('microscope', ['LS850T'])
def test_scan_over_rest_on_a_turret_scope_downloads_the_image_its_run_named(served, microscope):
    """On a turret scope a run's image names carry the objective; the twin takes the name from the run's listing, not by hand."""
    client, folder = served('scan')
    [job] = _jobs_of(client, 'start_single_scan')
    assert job['result']['status'] == 'completed', job
    assert (folder / 'first.tiff').is_file()


def _slice_steps_um(paths):
    from _lumascope.modules.image_utils import read_file_record

    z = sorted(read_file_record(p)['z_um'] for p in paths)
    return [round(b - a, 1) for a, b in itertools.pairwise(z)]


def test_z_stack_saved_writes_a_slice_per_step_of_its_range_and_their_maximum_projection():
    from _lumascope.modules.run_outcome import FilesOutcome, RunStatus

    outcome, files, slices, projection = _run_example('z_stack_saved')
    assert outcome.status is RunStatus.COMPLETED, outcome.message
    assert (files.status, files.written, len(slices)) == (FilesOutcome.WRITTEN, 5, 5)
    assert _slice_steps_um(slices) == [5.0] * 4
    assert projection == slices[0].parent / 'ZProject' / 'ZStack_BF_0000_zproj_max.tiff'
    assert projection.is_file()


@pytest.mark.slow
def test_z_stack_saved_over_rest_writes_the_same_slices_and_projection(served, prepared_settings):
    client, _ = served('z_stack_saved')
    [job] = _jobs_of(client, 'start_zstack')
    assert job['result']['status'] == 'completed', job
    files = _files_job(client, job)
    assert files['status'] == 'completed', files
    assert (files['result']['status'], files['result']['written']) == ('written', 5)
    run_dir = pathlib.Path(prepared_settings['live_folder']) / job['progress']['run_dir']['name']
    assert _slice_steps_um(sorted(run_dir.glob('*.tiff'))) == [5.0] * 4
    [build] = _jobs_of(client, 'start_build')
    assert build['status'] == 'completed', build
    [step] = build['result']['built']
    [projection] = [path['name'] for path in step['result']['artifact_paths']]
    assert (
        projection == f'{job["progress"]["run_dir"]["name"]}/ZProject/ZStack_BF_0000_zproj_max.tiff'
    )
    assert (pathlib.Path(prepared_settings['live_folder']) / projection).is_file()


def test_stop_a_run_ends_it_aborted_after_its_first_scan_with_its_images_written():
    from _lumascope.modules.run_outcome import FilesOutcome, RunStatus

    outcome, files = _run_example('stop_a_run')
    assert (outcome.status, outcome.reason) == (RunStatus.ABORTED, 'stopped')
    assert outcome.captures.captured == 3 < outcome.captures.asked
    assert (files.status, files.written) == (FilesOutcome.WRITTEN, 3)


@pytest.mark.slow
def test_stop_a_run_over_rest_ends_it_aborted_after_its_first_scan_with_its_images_written(
    served,
):
    client, _ = served('stop_a_run')
    [job] = _jobs_of(client, 'start_protocol')
    assert job['status'] == 'stopped', job
    outcome = job['result']
    assert (outcome['status'], outcome['reason']) == ('aborted', 'stopped')
    assert outcome['captures']['captured'] == 3 < outcome['captures']['asked']
    files = _files_job(client, job)
    assert (files['result']['status'], files['result']['written']) == ('written', 3)


@pytest.mark.parametrize('microscope', ['LS850T'])
def test_motion_moves_each_axis_within_its_travel_stops_a_move_and_turns_the_turret(microscope):
    """A scope with a stage and a turret: Z where it was sent, a started move ended by its stop or its arrival, the turret on slot 2."""
    z_travel, positions, stop_ended, turret = _run_example('motion')
    assert z_travel.min_um <= 4000.0 <= z_travel.max_um
    # The turret's change puts Z back where it was.
    assert positions['Z'].position_um == pytest.approx(4000.0, abs=1.0)
    assert {p.state for p in positions.values()} == {'idle'}, positions
    # The fast simulator can finish a short move before its stop lands.
    assert stop_ended in ('stopped', 'arrived')
    assert (turret.state, turret.slot) == ('idle', 2), turret


@pytest.mark.slow
@pytest.mark.parametrize('microscope', ['LS850T'])
def test_motion_over_rest_moves_stops_and_turns_the_turret(served, microscope):
    """The twin exits 0: every move's job completed, the stopped one ended stopped or arrived, the turret on slot 2."""
    client, _ = served('motion')
    stopped = _jobs_of(client, 'start_move_xy')[-1]
    assert stopped['status'] in ('completed', 'stopped'), stopped
    [turn] = _jobs_of(client, 'start_move_turret')
    assert turn['status'] == 'completed', turn
    assert client.get('/api/v1/scope/motion/turret_status').json()['slot'] == 2


def test_still_as_array_takes_a_lit_unsaturated_still_at_the_cameras_depth():
    still = _run_example('still_as_array')
    assert still.image.ndim == 2
    assert (still.record.held_channel, still.record.dark) == ('BF', False)
    assert 0 < still.image.max() < _full_scale(still.significant_bits)


@pytest.mark.slow
def test_still_as_array_over_rest_downloads_the_record_and_pixels_the_headers_describe(served):
    """The twin keeps the answer whole: its record, then exactly the pixels its headers shape."""
    import numpy as np

    _, folder = served('still_as_array')
    headers = {
        name.strip().lower(): value.strip()
        for name, _, value in (
            line.partition(':')
            for line in (folder / 'still.headers').read_text().splitlines()
            if ':' in line
        )
    }
    body = (folder / 'still.bin').read_bytes()
    size = int(headers['x-record-length'])
    record = json.loads(body[:size])
    rows, columns = (int(n) for n in headers['x-image-shape'].split(','))
    pixels = np.frombuffer(body[size:], dtype=np.dtype(headers['x-image-dtype']).newbyteorder('<'))
    assert pixels.size == rows * columns
    assert (record['held_channel'], record['dark']) == ('BF', False)
    assert 0 < pixels.max() < _full_scale(int(headers['x-significant-bits']))


def test_listen_hears_the_clamp_the_stage_and_every_event_of_its_scan():
    outcomes, positions, heard, steps_seen = _run_example('listen')
    assert 'value_clamped' in [note.reason for note in outcomes]
    assert {'X', 'Y'} <= set(positions)
    # Up to the scan's end in order, a frame after each step's start; the
    # run's end and its files' after it, in no fixed order.
    assert heard[:6] == [
        ('scan_started', 0),
        ('step_started', 0),
        ('frame_captured', 'BF'),
        ('step_started', 1),
        ('frame_captured', 'BF'),
        ('scan_ended', 0),
    ]
    assert sorted(heard[6:]) == [('files_written', 'written'), ('run_ended', 'completed')]
    # A poll sees only where the run is when it reads, so it may miss a step.
    assert set(steps_seen) <= {0, 1} and steps_seen == sorted(steps_seen)


@pytest.mark.slow
def test_listen_over_rest_hears_the_clamp_the_stage_and_its_runs_events_on_the_stream(served):
    """The stream sends the clamp as an outcome, the stage's moves, and the run's events but its frames."""
    client, folder = served('listen')
    [job] = _jobs_of(client, 'start_single_scan')
    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
    assert 'value_clamped' in [e['data']['reason'] for e in events if e['event'] == 'outcome']
    assert {'X', 'Y'} <= {e['data']['axis'] for e in events if e['event'] == 'position'}
    run_events = [
        e['event']
        for e in events
        if isinstance(e['data'], dict) and (e['data'].get('run') or {}).get('job') == job['id']
    ]
    assert run_events[:4] == ['scan_started', 'step_started', 'step_started', 'scan_ended']
    assert sorted(run_events[4:]) == ['files_written', 'run_ended']


def test_refusals_and_faults_meets_one_refusal_of_each_cause():
    from _lumascope.modules.exceptions import RefusalCause

    refusals = _run_example('refusals_and_faults')
    assert [(r.reason, r.cause) for r in refusals] == [
        ('position_unknown', RefusalCause.STATE),
        ('position_out_of_range', RefusalCause.REQUEST),
        ('not_connected', RefusalCause.RESTART),
    ]


def test_refusals_and_faults_over_rest_answers_each_problem(served):
    client, _ = served('refusals_and_faults')
    assert _jobs_of(client, 'start_move_z') == []
    [job] = _jobs_of(client, 'start_save_still')
    assert job['status'] == 'failed', job
    assert (job['error']['reason'], job['error']['status']) == ('not_connected', 503)


def test_control_session_acts_in_it_and_refuses_outside_it_and_after_it():
    still, held, ended = _run_example('control_session')
    assert still.file.is_file() and still.channel == 'BF'
    assert (held.reason, ended.reason) == ('control_session_held', 'control_session_ended')


@pytest.mark.slow
def test_control_session_over_rest_acts_in_it_and_refuses_outside_it_and_after_it(served):
    client, _ = served('control_session')
    assert _jobs_of(client, 'start_move_z') == []
    [job] = _jobs_of(client, 'start_save_still')
    assert job['status'] == 'completed', job
    assert job['result'][0]['channel'] == 'BF'
    assert client.get('/api/v1/control').json() is None


# The window example, run in a child process as a reader runs it and driven by
# its own buttons. A child, because the UI dispatcher is the process's one, the
# suite's stand-ins would make it not the real program, and a raise inside a Tk
# callback goes to stderr while the loop runs on. The child records the thread
# each of bring-up and the close ran on, and prints what each step left as
# one JSON line.
_WINDOW_DRIVER = r"""
import json, runpy, sys, threading, time, tkinter as tk

program, mode = sys.argv[1:]
example = runpy.run_path(program, run_name='window_example')
from lumascope import ScopeSession

ran_on = {}

def recorded(name, member):
    def call(*args, **kwargs):
        ran_on[name] = threading.current_thread().name
        return member(*args, **kwargs)
    return call

# Bring-up's body, which create and start_window_bring_up both run.
ScopeSession._compose = classmethod(recorded('create', ScopeSession._compose.__func__))
ScopeSession.shutdown = recorded('close', ScopeSession.shutdown)

settings_file = ScopeSession.user_settings_file('.')

def settings_on_disk():
    return settings_file.read_bytes() if settings_file.exists() else None

settings_before = settings_on_disk()

root = tk.Tk()
if sys.platform == 'darwin':
    # macOS's background app (activation policy Prohibited), so a run takes
    # nobody's focus: set once Tk has made the application, which it must
    # make itself, and before the loop's first event activates it.
    import ctypes, ctypes.util
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library('objc'))
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
    def send(restype, *argtypes):
        return ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(('objc_msgSend', objc))
    application = send(ctypes.c_void_p)(
        objc.objc_getClass(b'NSApplication'), objc.sel_registerName(b'sharedApplication')
    )
    assert send(ctypes.c_bool, ctypes.c_long)(application, objc.sel_registerName(b'setActivationPolicy:'), 2)
root.withdraw()
window = example['Window'](root)
destroyed = []
destroy = root.destroy
root.destroy = lambda: (destroyed.append(True), destroy())
requests = {}
send = window.request

def request(call, label, redraw=None):
    requests[label] = send(call, label, redraw)
    return requests[label]

window.request = request
left = {'window_thread': threading.current_thread().name}

def when(ready, then):
    root.after(20, lambda: then() if ready() else when(ready, then))

def ended(label):
    sent = requests.get(label)
    return sent is not None and sent.done() and sent.result().done()

def asked():
    box = getattr(window, 'objective_dialog', None)
    return box is not None and box.winfo_exists()

def answer_the_objective(then):
    for child in window.objective_dialog.winfo_children():
        if isinstance(child, tk.ttk.Button):
            child.invoke()
    when(lambda: 'CONFIRM_OBJECTIVE' in requests and requests['CONFIRM_OBJECTIVE'].done(), then)

def until(ready, then, record, seconds=20):
    # A bounded wait for what may never come, recorded either way, so the
    # parent hears False and the window still closes.
    give_up = time.monotonic() + seconds
    def check():
        if ready() or time.monotonic() > give_up:
            left[record] = bool(ready())
            then()
        else:
            root.after(20, check)
    root.after(20, check)

def move_the_turret():
    first = window.objective_dialog
    motion = window.session.scope.motion
    window.request(lambda: motion.move_turret(2), 'TURRET')
    until(lambda: asked() and window.objective_dialog is not first, window.close, 'asked_after_move')

def answer_elsewhere():
    # Answered as another client would answer it, not from the window's box.
    session = window.session
    question = session.objective_question
    window.request(
        lambda: session.confirm_objective(question.proposed, slot=question.turret_slot), 'ELSEWHERE'
    )
    until(lambda: not asked(), window.close, 'box_closed')

def record_the_start():
    left['status'] = window.status.cget('text')
    left['without_position'] = sorted(window.session.scope.motion.axes_without_position)
    window.close()

def save_a_still():
    window.buttons['still'].invoke()
    when(lambda: ended('SAVE_STILL') and window.status.cget('text').startswith('Saved '), scan)

def scan():
    left['still'] = [str(saved.file) for saved in requests['SAVE_STILL'].result().result()]
    left['still_status'] = window.status.cget('text')
    window.buttons['scan'].invoke()
    when(lambda: window.status.cget('text').startswith('Scan '), close)

def stop_while_the_request_runs():
    # Scan's request is held at its start until Stop is pressed, as a
    # scope's moves to the wells hold it: the press lands before the run
    # exists, whatever the tier.
    pressed = threading.Event()

    def held(call, label, redraw=None):
        if label == 'SCAN':
            inner = call
            call = lambda: (pressed.wait(30), inner())[1]
        return request(call, label, redraw)

    window.request = held
    window.buttons['scan'].invoke()
    window.buttons['stop'].invoke()
    left['request_done_at_stop'] = requests['SCAN'].done()
    pressed.set()
    when(lambda: window.status.cget('text').startswith('Scan '), close)

def close():
    outcome = window.scan.result()
    left['scan'] = [outcome.status, outcome.captures.captured, outcome.captures.asked]
    left['notices'] = list(window.notices.get(0, 'end'))
    window.close()

root.after(0, window.start)
if mode == 'walk':
    when(lambda: window.started and asked(), lambda: answer_the_objective(save_a_still))
elif mode == 'stop_while_moving':
    when(lambda: window.started and asked(), lambda: answer_the_objective(stop_while_the_request_runs))
elif mode == 'turret_moved':
    when(lambda: window.started and asked(), lambda: answer_the_objective(move_the_turret))
elif mode == 'answered_elsewhere':
    when(lambda: window.started and asked(), answer_elsewhere)
elif mode == 'home_failed':
    # The firmware's home of X stalls, injected before the startup motion
    # homes, as a scope whose X motor stalls does.
    start_startup_motion = ScopeSession.start_startup_motion

    def failing(session, *args, **kwargs):
        session.scope.simulation.fail_home('X', 'stall')
        return start_startup_motion(session, *args, **kwargs)

    ScopeSession.start_startup_motion = failing
    when(lambda: window.started, record_the_start)
elif mode == 'close_as_bring_up_ends':
    # The close pressed after bring-up has settled and before its answer
    # reaches the window's thread: run first, in the same turn of the loop
    # that carries the answer, which arrives only if the window still exists.
    def close_first(answer=window._bring_up_ended):
        window.close()
        if not destroyed:
            answer()

    window._bring_up_ended = close_first
else:
    root.after(0, window.close)
root.mainloop()
left['settings_unchanged'] = settings_on_disk() == settings_before

stopped = window.bring_up.exception()
left['bring_up'] = None if stopped is None else type(stopped).__name__
if window.session is not None:
    work = window.session.live_work
    left['closed'] = [work.lifecycle.name, [item.name for item in work.work]]
left['ran_on'] = ran_on
left['threads_left'] = [t.name for t in threading.enumerate() if t is not threading.current_thread() and not t.daemon]
print('LEFT ' + json.dumps(left))
"""


def _drive_the_window(mode, tmp_path):
    """What the window example left, driven in a child from the test's installation."""
    proc = subprocess.run(
        [sys.executable, '-c', _WINDOW_DRIVER, str(EXAMPLES_DIR / 'window' / 'window.py'), mode],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=os.getcwd(),
        env=launched_from(linked_checkout(tmp_path)),
    )
    assert proc.returncode == 0, f'stderr tail: {proc.stderr[-3000:]}'
    [line] = [line for line in proc.stdout.splitlines() if line.startswith('LEFT ')]
    return json.loads(line.removeprefix('LEFT '))


@pytest.mark.slow
@pytest.mark.needs_display
def test_the_window_saves_a_still_scans_and_closes_with_nothing_on_its_thread(tmp_path):
    """Bring-up ends, a still is saved and named, a two-well scan ends and the close ends with nothing left.

    Bring-up and the close never run on the window's thread, which they
    would hold for seconds. The installation's ``current.json`` is as it
    was: a simulated session's confirmations are not the scope's, and
    saved there a scope with no turret brought up from the same folder is
    never asked which objective is mounted.
    """
    from _lumascope.modules.image_utils import read_file_record

    left = _drive_the_window('walk', tmp_path)

    assert left['ran_on']['create'] != left['window_thread'], left['ran_on']
    assert left['ran_on']['close'] != left['window_thread'], left['ran_on']
    [still] = left['still']
    assert read_file_record(still)['channel'] == 'BF'
    assert left['still_status'] == f'Saved {pathlib.Path(still).name}', left
    assert left['settings_unchanged'] is True, left
    assert left['scan'] == ['completed', 2, 2], left
    assert left['closed'] == ['CLOSED', []]
    assert left['threads_left'] == []


@pytest.mark.slow
@pytest.mark.needs_display
def test_the_windows_stop_pressed_while_scans_request_runs_ends_the_scan_before_it_captures(
    tmp_path,
):
    """Stop pressed before Scan's request has started the run still stops that run.

    The request moves the stage to the wells before it starts the scan, so
    the run's own Operation is not the window's yet: the Stop goes through
    the request's, which holds it and stops the run the moment it starts.
    """
    left = _drive_the_window('stop_while_moving', tmp_path)

    assert left['request_done_at_stop'] is False, left
    assert left['scan'] == ['aborted', 0, 2], left
    assert left['closed'] == ['CLOSED', []]


@pytest.mark.slow
@pytest.mark.needs_display
def test_the_window_closed_as_bring_up_ends_closes_the_session(tmp_path):
    """A close between bring-up settling and the window taking the session still shuts the session down."""
    left = _drive_the_window('close_as_bring_up_ends', tmp_path)

    assert left['bring_up'] is None, left
    assert left['closed'] == ['CLOSED', []], left
    assert left['ran_on']['close'] != left['window_thread'], left['ran_on']
    assert left['threads_left'] == []


@pytest.mark.slow
@pytest.mark.needs_display
@pytest.mark.parametrize('microscope', ['LS850T'])
def test_the_window_asks_the_objective_again_when_the_turret_moves_to_an_unassigned_slot(
    microscope, tmp_path
):
    """The window hears the objective question's event, not one read at the startup's end.

    Answered for slot 1, a move to slot 2, which has no objective assigned,
    owes the question again: the window opens a new box for it, so a still
    and a scan are not refused ``objective_not_confirmed`` until a restart.
    """
    left = _drive_the_window('turret_moved', tmp_path)

    assert left['asked_after_move'] is True, left
    assert left['closed'] == ['CLOSED', []], left


@pytest.mark.slow
@pytest.mark.needs_display
def test_the_window_closes_its_objective_box_when_the_question_is_answered_elsewhere(tmp_path):
    """A None told closes the box open: an answer sent from it then would be refused or stale."""
    left = _drive_the_window('answered_elsewhere', tmp_path)

    assert left['box_closed'] is True, left
    assert left['closed'] == ['CLOSED', []], left


@pytest.mark.slow
@pytest.mark.needs_display
@pytest.mark.parametrize('simulator_tier', ['firmware'])
def test_the_window_says_which_axes_have_no_position_after_a_failed_home(simulator_tier, tmp_path):
    """A startup home that failed is never "Ready.": the status names each axis with no position.

    The firmware tier, since the fast motor board runs no firmware to fail
    a home (``fail_home``'s ``'not_injectable_on_board'``).
    """
    left = _drive_the_window('home_failed', tmp_path)

    assert left['without_position'], left
    assert left['status'] != 'Ready.', left
    for axis in left['without_position']:
        assert axis in left['status'], left
    assert left['closed'] == ['CLOSED', []], left


@pytest.mark.slow
@pytest.mark.needs_display
def test_the_window_closed_during_bring_up_stops_it_and_ends(tmp_path):
    """A close asked while the scope comes up stops bring-up at its next step and ends the window."""
    left = _drive_the_window('close_during_bring_up', tmp_path)

    assert left['bring_up'] == 'CancelledError', left
    assert 'closed' not in left, left
    assert left['ran_on'] == {'create': 'bring-up'}
    assert left['threads_left'] == []


def _scope_session_calls(path):
    """Every ``ScopeSession.<member>(...)`` call an example makes, as
    (member, positional count, keyword names, line)."""
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        if not isinstance(func.value, ast.Name) or func.value.id != 'ScopeSession':
            continue
        kwnames = [kw.arg for kw in node.keywords if kw.arg is not None]
        found.append((func.attr, len(node.args), kwnames, node.lineno))
    return found


def test_the_derived_corpus_is_not_empty():
    """A roster derived from a glob that matches nothing reports every
    property green over zero files, which is the failure mode a derived
    roster is supposed to remove rather than hide. The static checks'
    roster reaches below the folder itself, where every program that is not
    a script lives; a one-folder glob would pass over them unread."""
    assert EXAMPLES, f'no examples found under {EXAMPLES_DIR}'
    assert 'hello_postproc/hello_postproc/__init__.py' in PROGRAMS, (
        f'the static checks read no file below the folder itself: {PROGRAMS}'
    )


def test_every_example_obtains_a_scope_session():
    """The layer rule: an L2 caller reaches the instrument through the
    Session. An example that never names ScopeSession is teaching a
    reader to skip it."""

    def check(name):
        calls = _scope_session_calls(EXAMPLES_DIR / f'{name}.py')
        assert calls, (
            f'{name}.py never calls a ScopeSession member, so it demonstrates '
            'reaching the scope without the Session layer an L2 caller is '
            'required to come through. Build the session from the supported '
            'factory and take the composition root from session.scope.'
        )

    failed = failing_cases(EXAMPLES, check)
    assert not failed, failed


def test_every_session_call_resolves_and_binds():
    """The member an example names exists on the live class and accepts the
    arguments the example passes it -- resolution, not spelling, so a
    renamed factory is caught here instead of in a customer's terminal."""

    def check(program):
        from _lumascope.modules.scope_session import ScopeSession

        failures = []
        for member, nargs, kwnames, lineno in _scope_session_calls(EXAMPLES_DIR / program):
            target = getattr(ScopeSession, member, None)
            if target is None or not callable(target):
                failures.append(f'  {program}:{lineno}  ScopeSession.{member} does not resolve')
                continue
            try:
                inspect.signature(target).bind(
                    *(_SENTINEL,) * nargs, **dict.fromkeys(kwnames, _SENTINEL)
                )
            except TypeError as exc:
                failures.append(f'  {program}:{lineno}  ScopeSession.{member}(...) -> {exc}')

        assert not failures, (
            'A shipped example calls a ScopeSession member the live class will not '
            'accept. Correct the EXAMPLE to match the signature.\n' + '\n'.join(failures)
        )

    failed = failing_cases(PROGRAMS, check)
    assert not failed, failed


def _session_and_scope_chains(source):
    """``(receiver, chain, line)`` for each attribute chain read off ``session`` or ``scope``."""
    tree = ast.parse(source)
    inner = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or id(node) in inner:
            continue
        chain, value = [], node
        while isinstance(value, ast.Attribute):
            chain.append(value.attr)
            value = value.value
        if isinstance(value, ast.Name) and value.id in ('session', 'scope'):
            yield value.id, tuple(reversed(chain)), node.lineno


@pytest.fixture(scope='module')
def live_roots(tmp_path_factory):
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path_factory.mktemp('live'))), simulate=True
    )
    yield {'session': session, 'scope': session.scope}
    session.shutdown()


def _unmarked_calls(label, source, roots):
    from tests.guards.test_api_doc_guard import _first_unmarked_step

    return [
        f'  {label}:{line}  {receiver}.{".".join(chain)}  -> {step}'
        for receiver, chain, line in _session_and_scope_chains(source)
        if (step := _first_unmarked_step(roots[receiver], receiver, chain))
    ]


def test_every_example_reads_only_api_off_the_session_and_scope(live_roots):
    """What an example reaches through the session or the scope is a marked member
    at every step, so an example cannot teach an internal reader to build on."""
    failures = [
        failure
        for program in PROGRAMS
        for failure in _unmarked_calls(program, (EXAMPLES_DIR / program).read_text(), live_roots)
    ]
    assert not failures, (
        'A shipped example reaches a member that is not API. Rewrite the EXAMPLE to the '
        'marked member.\n' + '\n'.join(failures)
    )


def test_every_project_name_an_example_imports_is_api():
    """A name an example imports from the project is API, and its calls bind."""
    from tests.guards.test_api_doc_guard import project_name_failures

    failures = [
        failure
        for program in PROGRAMS
        for failure in project_name_failures(program, (EXAMPLES_DIR / program).read_text())
    ]
    assert not failures, (
        'A shipped example imports or calls a project name that is not API. Rewrite the '
        'EXAMPLE to the member that does the job.\n' + '\n'.join(failures)
    )


def test_a_planted_unmarked_read_and_import_are_reported(live_roots):
    from tests.guards.test_api_doc_guard import project_name_failures

    planted = (
        'from _lumascope.modules.image_save import save_image\n'
        "z = scope.motion.get_current_position('Z')\n"
        'scope.wellplate_loader.get_plate_list()\n'
    )
    reported = '\n'.join(
        _unmarked_calls('planted', planted, live_roots) + project_name_failures('planted', planted)
    )
    for expected in (
        'planted:1  _lumascope.modules.image_save.save_image  -> an unmarked function',
        'planted:2  scope.motion.get_current_position  -> MotionAPI.get_current_position',
        'planted:3  scope.wellplate_loader.get_plate_list  -> Lumascope.wellplate_loader',
    ):
        assert expected in reported, reported


HELLO_POSTPROC = EXAMPLES_DIR / 'hello_postproc'
TUTORIAL = REPO_ROOT / 'docs' / 'plugin-tutorial.md'


def test_the_plugin_tutorials_files_are_the_shipped_packages():
    """The tutorial shows the two files of each plugin api_examples ships, byte for byte, so neither drifts."""
    import re

    page = TUTORIAL.read_text(encoding='utf-8')
    differ = []
    for plugin in ('hello_postproc', 'image_table'):
        shown = {
            f'{plugin}/__init__.py': rf'### `{plugin}/__init__.py`\n\n```python\n(.*?)```\n',
            'pyproject.toml': rf'for the `{plugin}` package above:\n\n```toml\n(.*?)```\n',
        }
        for name, block in shown.items():
            text = re.search(block, page, re.S).group(1)
            if (EXAMPLES_DIR / plugin / name).read_text(encoding='utf-8') != text:
                differ.append(f'{plugin}/{name}')
    assert not differ, f'the tutorial and api_examples differ in: {differ}'


def test_the_hello_postproc_plugin_writes_its_summary_into_a_full_protocols_folder(tmp_path):
    """The tutorial's plugin, loaded as LumaViewPro loads it, runs after a Full Protocol with no call of its own."""
    import importlib.util
    from unittest.mock import patch

    from _lumascope.modules.plugins import PluginsToLoad
    from tests.test_composite_run_e2e import headless_settings, open_composite_session
    from tests.test_the_session_hosts_the_plugins import _drain_lane, _EntryPoint, _run_protocol

    package = HELLO_POSTPROC / 'hello_postproc' / '__init__.py'
    spec = importlib.util.spec_from_file_location('hello_postproc', package)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        with patch('importlib.metadata.entry_points', return_value=[_EntryPoint(plugin)]):
            session._load_plugins(PluginsToLoad.ALL)
        assert 'hello_postproc' in session.plugins.post_processing.names(), (
            session.plugin_health.not_loaded
        )
        run, _files = _run_protocol(runner, tmp_path)
        _drain_lane(session)
        run_dir = run.progress().run_dir

    summary = (run_dir / 'hello_postproc' / 'summary.txt').read_text(encoding='utf-8')
    tiffs = sorted(p.name for p in run_dir.glob('*.tif*'))
    assert tiffs, f'the run saved no TIFF: {sorted(p.name for p in run_dir.iterdir())}'
    assert f'tiff_count: {len(tiffs)}' in summary, summary
