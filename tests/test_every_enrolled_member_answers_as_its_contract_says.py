# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each enrolled member answers what its contract says, in Python and over REST alike.

A member's contract is its docstring's ``Raises:`` section (W0-R25). This is
the walk that holds a member to it, on the simulated scope, for the members
W0 changed the answers of: the path members, the motion members W0 gave
their stops and waits, ``frame_at_binning`` and
``apply_channel_settings``; and ``ScopeSession.create``, whose faults are an installation
file it cannot use and a simulated board that never answers. For each:

- **A valid call** answers, and its read-back shows what it did.
- **A bad argument** answers the refusal its contract names, with the
  reason it names, and changes nothing: the settings and the live folder
  are as they were.
- **An injected fault** (``scope.simulation``) answers the class its
  contract names.
- **A held scope** refuses each post-processing route as the door it
  enters says, the contract being the member's own section and its doors'.
- **Over REST** the same call answers the status and the problem body the
  server makes of the Python answer (``_lumascope.rest.problems.answered_by_member``).

An answer its contract does not declare fails the walk: the section is
where a caller learns what it may be told, so it is fixed with the code.

The builds' valid calls build from run folders the simulator saved
(``run_folders``); the support report's is made elsewhere
(``_VALID_PENDING``).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import math
import pathlib
import shutil
from collections.abc import Callable
from unittest import mock

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient

from _lumascope.drivers.exceptions import BoardPortFailedError
from _lumascope.drivers.registry import DriverNotLiveError
from _lumascope.drivers.sim_wire.backend import SimWireBackend
from _lumascope.drivers.simulated_tmcm6110 import SimulatedTmcm6110Backend
from _lumascope.modules import wire_encoding
from _lumascope.modules.api_surface import _function_of, admitted_by_of, raises_of
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CameraSettingFailedError,
    CameraSettingUnsupportedError,
    HardwareCommandRefusedError,
    HomingFaultError,
    InstallationFileError,
    PathRefusedError,
    MoveWaitExpiredError,
    PositionOutOfRangeError,
    PostProcessingRefusedError,
)
from _lumascope.modules.cell_count_method import CellCountMethod
from _lumascope.modules.image_mode import OutputFormat
from _lumascope.modules.post_processing_api import PostProcessingAPI, Stitch, Video, ZProject
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from _lumascope.rest.problems import DOORS, answered_by_member
from tests.guards.test_every_member_states_its_contract import (
    _ENTRY,
    _ROOT,
    _SECTION,
    _multi_reason,
)
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings, installation_of_its_own
from tests.stock_channels import LED0
from _lumascope.modules.lumascope_api.camera import AutoGainSettings

# The members whose valid call waits on a fixture this walk does not yet have.
_VALID_PENDING = {
    # A report runs for minutes; one is made on the simulator, and read
    # back, in tests/test_a_support_report_says_what_bring_up_found.py.
    'ScopeSession.make_support_report': 'its minutes of work',
}

ENROLLED = (
    'ScopeSession.save_protocol',
    'ScopeSession.load_protocol',
    'ScopeSession.apply_channel_settings',
    'ScopeSession.open_protocol',
    'ScopeSession.make_logs_zip',
    'ScopeSession.make_support_report',
    'ScopeSession.live_folder_listing',
    'PostProcessingAPI.build',
    'PostProcessingAPI.enhance',
    'PostProcessingAPI.count_cells',
    'PostProcessingAPI.graph_options',
    'PostProcessingAPI.graph',
    'MotionAPI.home',
    'MotionAPI.move_xy',
    'MotionAPI.move_z',
    'MotionAPI.wait_until_finished_moving',
    'CameraAPI.frame_at_binning',
    'ScopeSession.tiling_config',
    'ScopeSession.create',
)


@dataclasses.dataclass
class Scope:
    """A simulated session, its live folder, its REST client and a protocol on it."""

    session: ScopeSession
    live: pathlib.Path
    client: TestClient
    protocol: object = None
    handle: str = ''
    # The run folders a build's valid call copies, by kind (``run_folders``).
    runs: dict[str, pathlib.Path] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Valid:
    case: str
    member: str
    call: Callable[[Scope], object]
    # A sentence naming what the read-back did not show, or None.
    read_back: Callable[[Scope, object], str | None]
    wire: tuple[str, Callable[[Scope], dict]] | None = None


@dataclasses.dataclass(frozen=True)
class Bad:
    case: str
    member: str
    call: Callable[[Scope], object]
    refusal: type
    reason: str
    wire: tuple[str, Callable[[Scope], dict]] | None = None
    # Puts in the live folder what the call refuses, before the folder is
    # read for what the refusal must leave as it was.
    prepare: Callable[[Scope], object] | None = None


@dataclasses.dataclass(frozen=True)
class Fault:
    case: str
    member: str
    model: str
    cause: Callable[[Scope], object]
    call: Callable[[Scope], object]
    raised: type
    reason: str | None
    wire: tuple[str, Callable[[Scope], dict]] | None = None


def _contract(member: str) -> dict[str, str]:
    """``{class name: entry words}`` of the member's ``Raises:`` section and of each door it enters.

    A door's refusals are stated once, in the door's own section, and are
    the member's contract as much as its own entries, as a route's
    description says (``_lumascope.rest.problems.declared``).
    """
    owner, name = member.split('.')
    cls = wire_encoding.project_classes()[owner]
    function = _function_of(vars(cls)[name])
    docs = [inspect.getdoc(function) or '']
    docs += [inspect.getdoc(DOORS[door]) or '' for door in admitted_by_of(function)]
    entries: dict[str, str] = {}
    for doc in docs:
        section = _SECTION.search(doc)
        # A class may have several entries, one per condition: each is read.
        for name, words in _ENTRY.findall(section.group(1)) if section else ():
            entries[name] = entries.get(name, '') + words
    return entries


def _undeclared(member: str, raised: BaseException) -> str | None:
    """Why ``raised`` is not what ``member``'s contract says it may raise, or None."""
    entries = _contract(member)
    declared = [
        words
        for name, words in entries.items()
        if name in {k.__name__ for k in type(raised).__mro__}
    ]
    if not declared:
        return f'raised {type(raised).__name__}, which its Raises section does not name'
    reason = getattr(raised, 'reason', None)
    # Only a class with several reasons must say which, as the guard holds.
    several = (
        _multi_reason(_ROOT[type(raised).__name__]) if type(raised).__name__ in _ROOT else False
    )
    if several and reason and not any(reason in words for words in declared):
        return f'raised {type(raised).__name__} {reason!r}, a reason its entry does not name'
    return None


def _state(scope: Scope) -> tuple[dict, dict[str, str]]:
    """What a refused call must leave as it was: the settings and the live folder, each file by its contents."""
    files = {
        str(p.relative_to(scope.live)): (
            hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else 'folder'
        )
        for p in scope.live.rglob('*')
    }
    return copy.deepcopy(scope.session.settings), files


def _ask(scope: Scope, route: str, body: dict):
    """Call ``route`` as a wire client does: a read with GET, its arguments in
    the query string, any other member with POST and a JSON body; which, the
    route's own description says."""
    described = scope.client.app.openapi()['paths'][route.replace('{handle}', '{handle_id}')]
    path = _route(scope, route)
    if 'post' in described:
        return scope.client.post(path, json=body)
    query = []
    for name, value in body.items():
        if isinstance(value, dict):
            query += [(f'{name}.{field}', each) for field, each in value.items()]
        else:
            query += [(name, each) for each in (value if isinstance(value, list) else [value])]
    return scope.client.get(
        path, params=[(k, str(v).lower() if isinstance(v, bool) else str(v)) for k, v in query]
    )


# What every job's body carries, so a start's ended job answered 200 is read as the job it is.
_JOB_FIELDS = frozenset({'id', 'member', 'status', 'requested', 'ended', 'progress'})


def _wire_matches(scope: Scope, route: str, body: dict, expected: BaseException) -> str | None:
    """Why the REST answer differs from the problem the server makes of ``expected``, or None."""
    answer = _ask(scope, route, body)
    got = answer.json()
    # A start answers its operation's job, 202 while it runs and 200 once it
    # has ended; any call still running when the route stopped waiting is a
    # job too. The job's end is the answer, as a client reading the job is told.
    if answer.status_code == 202 or (
        answer.status_code == 200 and isinstance(got, dict) and set(got) >= _JOB_FIELDS
    ):
        while got['ended'] is None:
            got = scope.client.get(
                f'/api/v1/jobs/{got["id"]}', headers={'Prefer': 'wait=60'}
            ).json()
        got = got.get('error') or {}
        status = got.get('status', 200)
    else:
        status = answer.status_code
    if status < 400:
        return f'over REST answered {answer.status_code} {got}, not a problem'
    want = answered_by_member(expected, got.get('instance', '').removeprefix('urn:uuid:'))
    if status != want.status:
        return f'over REST answered {status}, not {want.status}: {got}'
    if got != want.body:
        return f'over REST answered {got}, not {want.body}'
    return None


def _make_scope(tmp_path: pathlib.Path, model: str = 'LS850', protocol: bool = True) -> Scope:
    """``model`` is a model name, with ``/firmware`` for the firmware tier."""
    model, _, tier = model.partition('/')
    live = tmp_path / f'live_{model}'
    live.mkdir(parents=True)
    (live / 'a_file.txt').write_text('not an image, not a folder')
    (live / 'a_folder').mkdir()
    # A folder where save_protocol would write its .tsv.
    (live / 'a_folder.tsv').mkdir()
    (live / 'images').mkdir()
    tifffile.imwrite(live / 'images' / 'frame.tif', np.full((64, 64), 100, dtype=np.uint16))
    # A cell-count results table to graph: a text column and two of numbers.
    (live / 'results.csv').write_text('file,count,mean_area\na.tif,3,1.5\nb.tif,5,2.5\n')
    session = ScopeSession.create(
        complete_settings(live_folder=str(live), microscope=model, simulator_tier=tier or 'fast'),
        simulate=True,
    )
    if tier or model == 'LS720':
        # The firmware tier and the TMCM-6110 home in the simulator as on
        # the bench; home_sim_scope's shortcut is the fast board's.
        session.scope.motion.home()
    elif session.scope.capabilities.has_focus:
        home_sim_scope(session.scope)
    # A protocol has steps only for a layer that acquires.
    session.set_channel_settings('BF', acquire='image')
    client = TestClient(build_app(session))
    client.__enter__()
    scope = Scope(session, live, client)
    if protocol:
        scope.protocol = session.new_protocol()
        scope.handle = client.post('/api/v1/new_protocol').json()['handle']
    return scope


def _close(scope: Scope) -> None:
    scope.client.__exit__(None, None, None)
    scope.session.shutdown()


@pytest.fixture
def scopes(tmp_path):
    made = []

    def make(model: str = 'LS850', protocol: bool = True) -> Scope:
        made.append(_make_scope(tmp_path / str(len(made)), model, protocol))
        return made[-1]

    yield make
    for scope in made:
        _close(scope)


def _over_a_well(session: ScopeSession) -> list[dict]:
    """Park over a plate position clear of the lower Z limit, and return it as a run's one position."""
    motion = session.scope.motion
    motion.move_xy(x_um=40000.0)
    motion.move_xy(y_um=30000.0)
    motion.move_z(1000.0)
    motion.wait_until_finished_moving(timeout_s=60)
    here = session.plate_position
    return [{'x': here.x_mm, 'y': here.y_mm, 'z': here.z_um, 'name': 'A1'}]


def _saved(live: pathlib.Path, start: Callable[[], object]) -> pathlib.Path:
    """The folder of the run *start* launches, once it has completed and its files are written."""
    before = set(live.rglob('protocol_record.tsv'))
    pending = start()
    outcome = pending.result(timeout=120)
    assert outcome.status == 'completed', outcome
    assert pending.files.result(timeout=60) is not None, "the run's files never finished"
    (record,) = set(live.rglob('protocol_record.tsv')) - before
    return record.parent


@pytest.fixture(scope='module')
def run_folders(tmp_path_factory):
    """Run folders the simulator saved: a 2x2 BF and LED 0 scan, a three-slice BF Z-stack, a three-scan time-lapse, a 1x1 BF and LED 0 scan saved as JPG.

    Made on a session of their own, so the walk's scope keeps its settings.
    """
    live = tmp_path_factory.mktemp('runs')
    session = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    try:
        home_sim_scope(session.scope)
        runner = session.protocol_runner
        session.set_channel_settings('BF', acquire='image')
        session.set_channel_settings(LED0, acquire='image')

        def scan(tiling: str) -> object:
            # Parked first: a run that ended may still be returning Z to its
            # start, and the config's current Z is refused while Z moves.
            positions = _over_a_well(session)
            config = session.get_sequenced_capture_config(tiling=tiling, use_zstacking=False)
            config['positions'] = positions
            return session.scope.protocols.create_protocol(input_config=config)

        launch = {'parent_dir': str(live), 'enable_image_saving': True}
        tiled = _saved(
            live,
            lambda: runner.start_single_scan(protocol=scan('2x2'), **launch),
        )
        session.set_setting('zstack.step_size_um', 10.0)
        session.set_setting('zstack.range_um', 20.0)
        _over_a_well(session)
        zstack = _saved(live, lambda: runner.start_zstack(channel='BF'))
        # Minutes and hours, as the protocol settings hold them: three scans a second apart.
        session.set_setting('protocol.period_minutes', 1 / 60)
        session.set_setting('protocol.duration_hours', 3 / 3600)
        timelapse = _saved(
            live,
            lambda: runner.start_protocol(protocol=scan('1x1'), **launch),
        )
        session.set_setting('image_output_format.run', OutputFormat.JPG)
        jpg = _saved(
            live,
            lambda: runner.start_single_scan(protocol=scan('1x1'), **launch),
        )
        yield {'tiled': tiled, 'zstack': zstack, 'timelapse': timelapse, 'jpg': jpg}
    finally:
        session.shutdown()


def _built_from(s: Scope, run: str, build: str) -> pathlib.Path:
    """A copy of run folder *run* in the scope's live folder, for *build* alone.

    A build writes its outputs into the folder it reads, so each takes the
    run as it was saved. The copy's name leads with the build's: a folder
    whose name ends in ``_video`` is read as a video recording.
    """
    own = s.live / f'{build}_{s.runs[run].name}'
    shutil.copytree(s.runs[run], own)
    return own


def _made(result, count: int) -> str | None:
    """What the build's answer does not show of *count* new outputs, each on disk, or None."""
    if len(result.artifact_paths) == count and all(
        path.is_file() for path in result.artifact_paths
    ):
        return None
    return f'{result}'


_AUTO_GAIN = AutoGainSettings(
    target_brightness=0.5,
    min_gain_db=0.0,
    max_gain_db=20.0,
)


def _create(settings: dict, **kwargs) -> None:
    """``create`` as its fault rows call it: a session that comes up is shut down at once."""
    ScopeSession.create(settings, simulate=True, **kwargs).shutdown()


def _broken_installation(name: str, content: str) -> str:
    """An installation of its own whose ``data/<name>`` holds ``content``."""
    root = installation_of_its_own()
    (root / 'data' / name).write_text(content)
    return str(root)


def _silent(backend: type, settings: dict) -> None:
    """``create`` with the simulated board ``backend`` finding no port to answer on."""
    # a stand-in by design: a fault the simulator cannot yet produce; no
    # SimulatedScope field makes a simulated board silent at bring-up
    with mock.patch.object(backend, 'comports', lambda self: []):
        _create(settings)


def _came_up(session: ScopeSession, model: str) -> str | None:
    """Why ``session`` is not a scope up as ``model``, or None; it is shut down either way."""
    try:
        return None if session.selected_model == model else f'came up as {session.selected_model}'
    finally:
        session.shutdown()


def _valid_rows() -> list[Valid]:
    method = CellCountMethod()
    return [
        Valid(
            'create, a simulated LS850',
            'ScopeSession.create',
            lambda s: ScopeSession.create(complete_settings(microscope='LS850'), simulate=True),
            lambda s, session: _came_up(session, 'LS850'),
        ),
        Valid(
            'frame_at_binning 2',
            'CameraAPI.frame_at_binning',
            lambda s: s.session.scope.camera.frame_at_binning(2),
            lambda s, frame: None if frame.width > 0 and frame.height > 0 else f'{frame}',
            ('/api/v1/scope/camera/frame_at_binning', lambda s: {'binning': 2}),
        ),
        Valid(
            'save_protocol, then load_protocol',
            'ScopeSession.save_protocol',
            lambda s: s.session.save_protocol(s.protocol, s.live / 'saved' / 'p.tsv'),
            lambda s, path: (
                None
                if s.session.load_protocol(path).num_steps == s.protocol.num_steps
                else 'the protocol read back has other steps'
            ),
            ('/api/v1/save_protocol', lambda s: {'protocol': s.handle, 'file_path': 'wire/p.tsv'}),
        ),
        Valid(
            'load_protocol',
            'ScopeSession.load_protocol',
            lambda s: s.session.load_protocol(
                s.session.save_protocol(s.protocol, s.live / 'loaded' / 'p.tsv')
            ),
            lambda s, loaded: (
                None
                if loaded.num_steps == s.protocol.num_steps
                else 'the protocol loaded has other steps'
            ),
            ('/api/v1/load_protocol', lambda s: {'file_path': 'loaded/p.tsv'}),
        ),
        Valid(
            'apply_channel_settings',
            'ScopeSession.apply_channel_settings',
            lambda s: (
                s.session.set_channel_settings('BF', illumination_ma=9.0),
                s.session.apply_channel_settings(s.protocol),
            ),
            lambda s, _: (
                None
                if s.session.channel_settings('BF').illumination_ma
                == s.protocol.channel_settings['BF'].illumination_ma
                != 9.0
                else f'BF holds {s.session.channel_settings("BF")}'
            ),
            ('/api/v1/apply_channel_settings', lambda s: {'protocol': s.handle}),
        ),
        Valid(
            'open_protocol',
            'ScopeSession.open_protocol',
            lambda s: s.session.open_protocol(
                s.session.save_protocol(s.protocol, s.live / 'opened' / 'p.tsv')
            ),
            lambda s, opened: (
                None
                if opened.num_steps == s.protocol.num_steps
                else 'the protocol opened has other steps'
            ),
        ),
        Valid(
            'live_folder_listing',
            'ScopeSession.live_folder_listing',
            lambda s: s.session.live_folder_listing('images'),
            lambda s, listing: None if 'frame.tif' in str(listing) else f'{listing}',
            ('/api/v1/live_folder_listing', lambda s: {'name': 'images'}),
        ),
        Valid(
            'make_logs_zip',
            'ScopeSession.make_logs_zip',
            lambda s: s.session.make_logs_zip(output_dir=s.live / 'logs'),
            lambda s, saved: None if any((s.live / 'logs').glob('*.zip')) else 'no zip',
        ),
        Valid(
            'enhance one image',
            'PostProcessingAPI.enhance',
            lambda s: s.session.post_processing.enhance(s.live / 'images' / 'frame.tif'),
            lambda s, result: None if result.created else f'{result}',
        ),
        Valid(
            'stitch a 2x2 scan',
            'PostProcessingAPI.build',
            lambda s: pp(s).build(_built_from(s, 'tiled', 'stitch'), stitch=Stitch()),
            # One stitched image a channel.
            lambda s, result: _made(result.built[0].result, 2),
        ),
        Valid(
            'composite a two-channel scan',
            'PostProcessingAPI.build',
            lambda s: pp(s).build(_built_from(s, 'tiled', 'composite'), composite=True),
            # One composite a tile.
            lambda s, result: _made(result.built[0].result, 4),
        ),
        Valid(
            'zproject a Z-stack',
            'PostProcessingAPI.build',
            lambda s: pp(s).build(
                _built_from(s, 'zstack', 'zproject'), zproject=ZProject(method='max')
            ),
            lambda s, result: _made(result.built[0].result, 1),
        ),
        Valid(
            'video of a time-lapse',
            'PostProcessingAPI.build',
            lambda s: pp(s).build(_built_from(s, 'timelapse', 'video'), video=Video()),
            # One video a channel.
            lambda s, result: _made(result.built[0].result, 2),
        ),
        Valid(
            'count_cells',
            'PostProcessingAPI.count_cells',
            lambda s: s.session.post_processing.count_cells(s.live / 'images', method=method),
            lambda s, result: None if (s.live / 'images' / 'results.csv').is_file() else 'no csv',
        ),
        Valid(
            'graph_options',
            'PostProcessingAPI.graph_options',
            lambda s: pp(s).graph_options(s.live / 'results.csv', x='count', y='mean_area'),
            lambda s, options: (
                None
                if (options.x_axes, options.y_axes) == (('count', 'mean_area'),) * 2
                and 'linear' in options.trendlines
                else f'{options}'
            ),
            (
                '/api/v1/post_processing/graph_options',
                lambda s: {'results': 'results.csv', 'x': 'count', 'y': 'mean_area'},
            ),
        ),
        Valid(
            'graph',
            'PostProcessingAPI.graph',
            lambda s: pp(s).graph(
                s.live / 'results.csv',
                s.live / 'graphs' / 'g.png',
                x='count',
                y='mean_area',
                trendline='linear',
            ),
            lambda s, _: None if (s.live / 'graphs' / 'g.png').is_file() else 'no png',
            (
                '/api/v1/post_processing/graph',
                lambda s: {
                    'results': 'results.csv',
                    'file_path': 'wire_graphs/g.png',
                    'x': 'count',
                    'y': 'mean_area',
                },
            ),
        ),
        Valid(
            'move_xy',
            'MotionAPI.move_xy',
            lambda s: s.session.scope.motion.move_xy(60000.0, 40000.0),
            lambda s, _: (
                None
                if all(
                    math.isclose(s.session.scope.motion.read_actual_position(a), um, abs_tol=1.0)
                    for a, um in (('X', 60000.0), ('Y', 40000.0))
                )
                else f'X, Y at {s.session.scope.motion.read_actual_position("X")}, '
                f'{s.session.scope.motion.read_actual_position("Y")}'
            ),
        ),
        Valid(
            'move_z',
            'MotionAPI.move_z',
            lambda s: s.session.scope.motion.move_z(1000.0),
            lambda s, _: (
                None
                if math.isclose(
                    s.session.scope.motion.read_actual_position('Z'), 1000.0, abs_tol=1.0
                )
                else f'Z at {s.session.scope.motion.read_actual_position("Z")}'
            ),
        ),
        Valid(
            'wait_until_finished_moving',
            'MotionAPI.wait_until_finished_moving',
            lambda s: s.session.scope.motion.wait_until_finished_moving(timeout_s=5.0),
            lambda s, _: None,
        ),
        Valid(
            'home',
            'MotionAPI.home',
            lambda s: s.session.scope.motion.home(),
            lambda s, _: (
                'not homed' if s.session.scope.motion.axes_without_position.keys() - {'T'} else None
            ),
        ),
        Valid(
            'tiling_config',
            'ScopeSession.tiling_config',
            lambda s: s.session.tiling_config,
            lambda s, grids: None if grids.default in grids.available else f'{grids}',
            ('/api/v1/tiling_config', lambda s: {}),
        ),
    ]


def pp(s: Scope):
    return s.session.post_processing


def _bad_rows() -> list[Bad]:
    method = CellCountMethod()
    rows = [
        Bad(
            'frame_at_binning 0',
            'CameraAPI.frame_at_binning',
            lambda s: s.session.scope.camera.frame_at_binning(0),
            CameraSettingUnsupportedError,
            'binning_unsupported',
            ('/api/v1/scope/camera/frame_at_binning', lambda s: {'binning': 0}),
        ),
        Bad(
            'save_protocol into a folder',
            'ScopeSession.save_protocol',
            lambda s: s.session.save_protocol(s.protocol, s.live / 'a_folder.tsv'),
            PathRefusedError,
            'not_a_file',
            (
                '/api/v1/save_protocol',
                lambda s: {'protocol': s.handle, 'file_path': 'a_folder.tsv'},
            ),
        ),
        Bad(
            'save_protocol under a file',
            'ScopeSession.save_protocol',
            lambda s: s.session.save_protocol(s.protocol, s.live / 'a_file.txt' / 'p.tsv'),
            PathRefusedError,
            'not_a_folder',
            (
                '/api/v1/save_protocol',
                lambda s: {'protocol': s.handle, 'file_path': 'a_file.txt/p.tsv'},
            ),
        ),
        Bad(
            'save_protocol without .tsv',
            'ScopeSession.save_protocol',
            lambda s: s.session.save_protocol(s.protocol, s.live / 'plate1'),
            PathRefusedError,
            'wrong_extension',
            (
                '/api/v1/save_protocol',
                lambda s: {'protocol': s.handle, 'file_path': 'plate1'},
            ),
        ),
        Bad(
            'load_protocol missing',
            'ScopeSession.load_protocol',
            lambda s: s.session.load_protocol(s.live / 'nothing_here' / 'p.tsv'),
            PathRefusedError,
            'path_not_found',
            ('/api/v1/load_protocol', lambda s: {'file_path': 'nothing_here/p.tsv'}),
        ),
        Bad(
            'load_protocol a folder',
            'ScopeSession.load_protocol',
            lambda s: s.session.load_protocol(s.live / 'a_folder'),
            PathRefusedError,
            'not_a_file',
            ('/api/v1/load_protocol', lambda s: {'file_path': 'a_folder'}),
        ),
        Bad(
            'open_protocol missing',
            'ScopeSession.open_protocol',
            lambda s: s.session.open_protocol(s.live / 'nothing_here' / 'p.tsv'),
            PathRefusedError,
            'path_not_found',
        ),
        Bad(
            'open_protocol a folder',
            'ScopeSession.open_protocol',
            lambda s: s.session.open_protocol(s.live / 'a_folder'),
            PathRefusedError,
            'not_a_file',
        ),
        Bad(
            'make_logs_zip under a file',
            'ScopeSession.make_logs_zip',
            lambda s: s.session.make_logs_zip(output_dir=s.live / 'a_file.txt' / 'out'),
            PathRefusedError,
            'not_a_folder',
            ('/api/v1/start_make_logs_zip', lambda s: {'output_dir': 'a_file.txt/out'}),
        ),
        Bad(
            'make_logs_zip into a file',
            'ScopeSession.make_logs_zip',
            lambda s: s.session.make_logs_zip(output_dir=s.live / 'a_file.txt'),
            PathRefusedError,
            'not_a_folder',
            ('/api/v1/start_make_logs_zip', lambda s: {'output_dir': 'a_file.txt'}),
        ),
        Bad(
            'make_support_report into a file',
            'ScopeSession.make_support_report',
            lambda s: s.session.make_support_report(output_dir=s.live / 'a_file.txt'),
            PathRefusedError,
            'not_a_folder',
            ('/api/v1/start_make_support_report', lambda s: {'output_dir': 'a_file.txt'}),
        ),
        Bad(
            'live_folder_listing missing',
            'ScopeSession.live_folder_listing',
            lambda s: s.session.live_folder_listing('nothing_here'),
            PathRefusedError,
            'path_not_found',
            ('/api/v1/live_folder_listing', lambda s: {'name': 'nothing_here'}),
        ),
        Bad(
            'live_folder_listing a file',
            'ScopeSession.live_folder_listing',
            lambda s: s.session.live_folder_listing('a_file.txt'),
            PathRefusedError,
            'not_a_folder',
            ('/api/v1/live_folder_listing', lambda s: {'name': 'a_file.txt'}),
        ),
        Bad(
            'enhance missing',
            'PostProcessingAPI.enhance',
            lambda s: pp(s).enhance(s.live / 'nothing_here'),
            PathRefusedError,
            'path_not_found',
            ('/api/v1/post_processing/start_enhance', lambda s: {'target': 'nothing_here'}),
        ),
        Bad(
            'enhance a file that is not an image',
            'PostProcessingAPI.enhance',
            lambda s: pp(s).enhance(s.live / 'a_file.txt'),
            PostProcessingRefusedError,
            'image_unreadable',
            ('/api/v1/post_processing/start_enhance', lambda s: {'target': 'a_file.txt'}),
        ),
        Bad(
            'count_cells missing',
            'PostProcessingAPI.count_cells',
            lambda s: pp(s).count_cells(s.live / 'nothing_here', method=method),
            PathRefusedError,
            'path_not_found',
            (
                '/api/v1/post_processing/start_count_cells',
                lambda s: {'folder': 'nothing_here', 'method': method.to_dict()},
            ),
        ),
        Bad(
            'count_cells an unusable method',
            'PostProcessingAPI.count_cells',
            lambda s: pp(s).count_cells(
                s.live / 'images', method=CellCountMethod(pixels_per_um=0.0)
            ),
            PostProcessingRefusedError,
            'method_invalid',
            (
                '/api/v1/post_processing/start_count_cells',
                lambda s: {
                    'folder': 'images',
                    'method': {**method.to_dict(), 'pixels_per_um': 0.0},
                },
            ),
        ),
        Bad(
            'graph_options of a missing file',
            'PostProcessingAPI.graph_options',
            lambda s: pp(s).graph_options(s.live / 'nothing_here.csv'),
            PathRefusedError,
            'path_not_found',
            ('/api/v1/post_processing/graph_options', lambda s: {'results': 'nothing_here.csv'}),
        ),
        Bad(
            'graph_options with a text column as X',
            'PostProcessingAPI.graph_options',
            lambda s: pp(s).graph_options(s.live / 'results.csv', x='file', y='count'),
            PostProcessingRefusedError,
            'axis_not_plottable',
            (
                '/api/v1/post_processing/graph_options',
                lambda s: {'results': 'results.csv', 'x': 'file', 'y': 'count'},
            ),
        ),
        Bad(
            'graph to a name without .png',
            'PostProcessingAPI.graph',
            lambda s: pp(s).graph(
                s.live / 'results.csv', s.live / 'g.v2', x='count', y='mean_area'
            ),
            PathRefusedError,
            'wrong_extension',
            (
                '/api/v1/post_processing/graph',
                lambda s: {
                    'results': 'results.csv',
                    'file_path': 'g.v2',
                    'x': 'count',
                    'y': 'mean_area',
                },
            ),
        ),
        Bad(
            'graph of a missing file',
            'PostProcessingAPI.graph',
            lambda s: pp(s).graph(
                s.live / 'nothing_here.csv', s.live / 'g.png', x='count', y='mean_area'
            ),
            PathRefusedError,
            'path_not_found',
            (
                '/api/v1/post_processing/graph',
                lambda s: {
                    'results': 'nothing_here.csv',
                    'file_path': 'g.png',
                    'x': 'count',
                    'y': 'mean_area',
                },
            ),
        ),
        Bad(
            'graph with no X chosen',
            'PostProcessingAPI.graph',
            lambda s: pp(s).graph(s.live / 'results.csv', s.live / 'g.png', x=None, y='mean_area'),
            PostProcessingRefusedError,
            'graph_incomplete',
            (
                '/api/v1/post_processing/graph',
                lambda s: {
                    'results': 'results.csv',
                    'file_path': 'g.png',
                    'x': None,
                    'y': 'mean_area',
                },
            ),
        ),
        Bad(
            'graph with a text column as X',
            'PostProcessingAPI.graph',
            lambda s: pp(s).graph(s.live / 'results.csv', s.live / 'g.png', x='file', y='count'),
            PostProcessingRefusedError,
            'axis_not_plottable',
            (
                '/api/v1/post_processing/graph',
                lambda s: {
                    'results': 'results.csv',
                    'file_path': 'g.png',
                    'x': 'file',
                    'y': 'count',
                },
            ),
        ),
        Bad(
            'home an axis that is not one',
            'MotionAPI.home',
            lambda s: s.session.scope.motion.home('Q'),
            ArgumentRefusedError,
            'not_offered',
            ('/api/v1/scope/motion/start_home', lambda s: {'target': 'Q'}),
        ),
        Bad(
            'move_z past the travel',
            'MotionAPI.move_z',
            lambda s: s.session.scope.motion.move_z(1e9),
            PositionOutOfRangeError,
            'position_out_of_range',
            ('/api/v1/scope/motion/start_move_z', lambda s: {'z_um': 1e9}),
        ),
        Bad(
            # No wire row: JSON carries no NaN.
            'wait_until_finished_moving with a NaN timeout',
            'MotionAPI.wait_until_finished_moving',
            lambda s: s.session.scope.motion.wait_until_finished_moving(timeout_s=float('nan')),
            ArgumentRefusedError,
            'not_a_number',
        ),
    ]
    # A build's closed-set settings are refused by its settings record, before
    # the call (tests/test_post_processing_is_a_session_member.py); any other
    # by the build.
    route = '/api/v1/post_processing/start_build'
    for name, chosen, wire_chosen in (
        ('stitch', lambda: {'stitch': Stitch()}, {'stitch': {'mode': 'quality'}}),
        ('zproject', lambda: {'zproject': ZProject(method='max')}, {'zproject': {'method': 'max'}}),
        ('composite', lambda: {'composite': True}, {'composite': True}),
        (
            'video',
            lambda: {'video': Video()},
            {'video': {'frame_rate_fps': None, 'timestamp_overlay': True}},
        ),
    ):
        for case, given, reason in (
            ('missing', 'nothing_here', 'path_not_found'),
            ('a file', 'a_file.txt', 'not_a_folder'),
        ):
            rows.append(
                Bad(
                    f'{name} {case}',
                    'PostProcessingAPI.build',
                    lambda s, chosen=chosen, given=given: pp(s).build(s.live / given, **chosen()),
                    PathRefusedError,
                    reason,
                    (route, lambda s, given=given, extra=wire_chosen: {'folder': given, **extra}),
                )
            )
    # A folder a build cannot build from stops the call with that build's
    # own refusal, unchanged.
    rows.append(
        Bad(
            'stitch a folder no run saved',
            'PostProcessingAPI.build',
            lambda s: pp(s).build(s.live / 'images', stitch=Stitch()),
            PostProcessingRefusedError,
            'protocol_data_unreadable',
            (route, lambda s: {'folder': 'images', 'stitch': {'mode': 'quality'}}),
        )
    )
    # A refused build writes nothing in the folder it read, so the same
    # build asked again over REST is refused the same way.
    rows.append(
        Bad(
            'stitch a run saved as JPG',
            'PostProcessingAPI.build',
            lambda s: pp(s).build(s.live / 'stitch_jpg', stitch=Stitch()),
            PostProcessingRefusedError,
            'unsupported_source_format',
            (route, lambda s: {'folder': 'stitch_jpg', 'stitch': {'mode': 'quality'}}),
            prepare=lambda s: shutil.copytree(s.runs['jpg'], s.live / 'stitch_jpg'),
        )
    )
    rows.append(
        Bad(
            'video an unusable frame_rate_fps',
            'PostProcessingAPI.build',
            lambda s: pp(s).build(s.live / 'images', video=Video(frame_rate_fps=0.0)),
            PostProcessingRefusedError,
            'invalid_setting',
            (
                route,
                lambda s: {
                    'folder': 'images',
                    'video': {'frame_rate_fps': 0.0, 'timestamp_overlay': False},
                },
            ),
        )
    )
    return rows


def _bf_differs_from_a_protocol(s: Scope) -> None:
    """A protocol on ``s`` whose BF row the shown BF no longer holds, its gain and its current."""
    s.session.show_channel('BF')
    s.session.set_channel_settings('BF', illumination_ma=20.0, gain_db=6.0)
    s.protocol = s.session.new_protocol()
    s.handle = s.client.post('/api/v1/new_protocol').json()['handle']
    s.session.set_channel_settings('BF', illumination_ma=10.0, gain_db=3.0)


def _fault_rows() -> list[Fault]:
    return [
        # create's faults are met as it builds its own scope; the row's
        # fixture scope takes no part.
        Fault(
            'create on an installation whose objectives file holds no objective',
            'ScopeSession.create',
            'LS850',
            lambda s: None,
            lambda s: _create(
                complete_settings(),
                installation_path=_broken_installation('objectives.json', '{"not": "objectives"}'),
            ),
            InstallationFileError,
            None,
        ),
        Fault(
            'create on an installation whose labware file is a list',
            'ScopeSession.create',
            'LS850',
            lambda s: None,
            lambda s: _create(
                complete_settings(), installation_path=_broken_installation('labware.json', '[]')
            ),
            InstallationFileError,
            None,
        ),
        Fault(
            'create of an LS720 whose simulated TMCM-6110 never answers',
            'ScopeSession.create',
            'LS850',
            lambda s: None,
            lambda s: _silent(SimulatedTmcm6110Backend, complete_settings(microscope='LS720')),
            DriverNotLiveError,
            None,
        ),
        Fault(
            'create on the firmware tier whose simulated motor board never answers',
            'ScopeSession.create',
            'LS850',
            lambda s: None,
            lambda s: _silent(SimWireBackend, complete_settings(simulator_tier='firmware')),
            DriverNotLiveError,
            None,
        ),
        Fault(
            'apply_channel_settings with the camera refusing the gain',
            'ScopeSession.apply_channel_settings',
            'LS850',
            lambda s: (
                _bf_differs_from_a_protocol(s),
                s.session.scope.simulation.refuse_camera_write('gain', 'raise'),
            ),
            lambda s: s.session.apply_channel_settings(s.protocol),
            CameraSettingFailedError,
            'camera_rejected',
            ('/api/v1/apply_channel_settings', lambda s: {'protocol': s.handle}),
        ),
        Fault(
            'apply_channel_settings with the lit LED refusing its current',
            'ScopeSession.apply_channel_settings',
            'LS620',
            lambda s: (
                _bf_differs_from_a_protocol(s),
                s.session.light_shown_channel(True),
                s.session.scope.simulation.refuse_led_write(),
            ),
            lambda s: s.session.apply_channel_settings(s.protocol),
            BoardPortFailedError,
            'board_port_failed',
            ('/api/v1/apply_channel_settings', lambda s: {'protocol': s.handle}),
        ),
        Fault(
            'frame_at_binning with the camera removed',
            'CameraAPI.frame_at_binning',
            'LS850',
            lambda s: s.session.scope.simulation.remove_camera(),
            lambda s: s.session.scope.camera.frame_at_binning(2),
            HardwareCommandRefusedError,
            'not_connected',
            ('/api/v1/scope/camera/frame_at_binning', lambda s: {'binning': 2}),
        ),
        Fault(
            'wait_until_finished_moving on a held move',
            'MotionAPI.wait_until_finished_moving',
            'LS850',
            lambda s: (
                s.session.scope.simulation.start_hold_axis('Z'),
                s.session.scope.motion.start_move_z(
                    s.session.scope.motion.read_actual_position('Z') + 1000.0
                ),
            ),
            lambda s: s.session.scope.motion.wait_until_finished_moving(timeout_s=0.2),
            MoveWaitExpiredError,
            'still_moving',
            # In-process: a wire client reads its move's job instead.
            None,
        ),
        Fault(
            'home with the Z motor stalling',
            'MotionAPI.home',
            'LS850T/firmware',
            lambda s: s.session.scope.simulation.fail_home('Z', 'stall'),
            lambda s: s.session.scope.motion.home('Z'),
            HomingFaultError,
            None,
            ('/api/v1/scope/motion/start_home', lambda s: {'target': 'Z'}),
        ),
        Fault(
            'home with the lid open',
            'MotionAPI.home',
            'LS720',
            lambda s: s.session.scope.simulation.interlock(lid_open=True),
            lambda s: s.session.scope.motion.home(),
            HardwareCommandRefusedError,
            'lid_open_before_motion',
            ('/api/v1/scope/motion/start_home', lambda s: {}),
        ),
        Fault(
            # The lid stops X and Y; Z moves with it open.
            'move_xy X with the lid open',
            'MotionAPI.move_xy',
            'LS720',
            lambda s: s.session.scope.simulation.interlock(lid_open=True),
            lambda s: s.session.scope.motion.move_xy(x_um=1000.0),
            HardwareCommandRefusedError,
            'lid_open_before_motion',
            ('/api/v1/scope/motion/start_move_xy', lambda s: {'x_um': 1000.0}),
        ),
    ]


def _route(scope: Scope, route: str) -> str:
    return route.replace('{handle}', scope.handle)


def test_every_enrolled_member_has_its_rows():
    covered = {row.member for row in (*_valid_rows(), *_bad_rows(), *_fault_rows())}
    valid = {row.member for row in _valid_rows()} | set(_VALID_PENDING)
    assert set(ENROLLED) - covered == set()
    assert set(ENROLLED) - valid == set(), 'give each a valid row, or name what it waits on'


@pytest.mark.slow
def test_every_enrolled_member_answers_as_its_contract_says(scopes, run_folders):
    scope = scopes()
    scope.runs = run_folders
    wrong = []
    for row in _valid_rows():
        try:
            answered = row.call(scope)
        except Exception as raised:  # each offender is named in the one failure
            wrong.append(f'{row.case}: raised {type(raised).__name__}: {raised}')
            continue
        missing = row.read_back(scope, answered)
        if missing:
            wrong.append(f'{row.case}: {missing}')
        if row.wire is not None:
            route, body = row.wire
            answer = _ask(scope, route, body(scope))
            if answer.status_code != 200:
                wrong.append(f'{row.case}: over REST answered {answer.status_code} {answer.json()}')
    for row in _bad_rows():
        if row.prepare is not None:
            row.prepare(scope)
        before = _state(scope)
        try:
            row.call(scope)
        except Exception as raised:  # each offender is named in the one failure
            if not isinstance(raised, row.refusal) or getattr(raised, 'reason', None) != row.reason:
                wrong.append(
                    f'{row.case}: raised {type(raised).__name__} '
                    f'{getattr(raised, "reason", None)!r}, not {row.reason!r}'
                )
                continue
            undeclared = _undeclared(row.member, raised)
            if undeclared:
                wrong.append(f'{row.case}: {undeclared}')
            if _state(scope) != before:
                wrong.append(f'{row.case}: the refusal changed the settings or the live folder')
            if row.wire is not None:
                route, body = row.wire
                differs = _wire_matches(scope, route, body(scope), raised)
                if differs:
                    wrong.append(f'{row.case}: {differs}')
                if _state(scope) != before:
                    wrong.append(
                        f'{row.case}: the refusal over REST changed the settings or the live folder'
                    )
        else:
            wrong.append(f'{row.case}: was not refused')
    assert wrong == [], '\n'.join(wrong)


def test_build_names_every_refusal_its_builds_pass_on():
    # ``build`` raises a stopped build's refusal unchanged, and a call of one
    # build refuses ``no_data`` as that build's own member (only beside other
    # builds is one with nothing to do skipped), so its section quotes every
    # build's reasons, beside its own ``invalid_setting``.
    def refusals(member: str) -> set[str]:
        doc = inspect.getdoc(_function_of(vars(PostProcessingAPI)[member])) or ''
        return {
            reason
            for name, quoted in raises_of(doc)
            if name == 'PostProcessingRefusedError'
            for reason in quoted
        }

    passed_on = set().union(*(refusals(m) for m in ('zproject', 'stitch', 'composite', 'video')))
    assert refusals('build') == passed_on | {'invalid_setting'}


def test_a_build_asked_while_the_scope_is_held_answers_as_its_contract_says(scopes):
    # Each post-processing route enters the build's admission, whose own
    # ``Raises:`` states the refusal; the hold spans the Python call and the
    # wire's, so each is asked while the scope is held.
    scope = scopes(protocol=False)
    method = CellCountMethod()
    asked = (
        (
            'PostProcessingAPI.build',
            lambda: pp(scope).build(scope.live / 'images', stitch=Stitch()),
            (
                '/api/v1/post_processing/start_build',
                {'folder': 'images', 'stitch': {'mode': 'quality'}},
            ),
        ),
        (
            'PostProcessingAPI.enhance',
            lambda: pp(scope).enhance(scope.live / 'images' / 'frame.tif'),
            ('/api/v1/post_processing/start_enhance', {'target': 'images/frame.tif'}),
        ),
        (
            'PostProcessingAPI.count_cells',
            lambda: pp(scope).count_cells(scope.live / 'images', method=method),
            (
                '/api/v1/post_processing/start_count_cells',
                {'folder': 'images', 'method': method.to_dict()},
            ),
        ),
        (
            'PostProcessingAPI.graph',
            lambda: pp(scope).graph(
                scope.live / 'results.csv', scope.live / 'g.png', x='count', y='mean_area'
            ),
            (
                '/api/v1/post_processing/graph',
                {'results': 'results.csv', 'file_path': 'g.png', 'x': 'count', 'y': 'mean_area'},
            ),
        ),
    )
    wrong = []
    with scope.session.diagnostic_claim():
        for member, call, (route, body) in asked:
            try:
                call()
            except PostProcessingRefusedError as raised:
                if raised.reason != 'scope_held':
                    wrong.append(f'{member}: refused {raised.reason!r}, not scope_held')
                    continue
                said = _undeclared(member, raised) or _wire_matches(scope, route, body, raised)
                if said:
                    wrong.append(f'{member}: {said}')
            else:
                wrong.append(f'{member}: was not refused')
    assert wrong == [], '\n'.join(wrong)


@pytest.mark.slow
def test_every_injected_fault_answers_as_the_contract_says(scopes):
    wrong = []
    for row in _fault_rows():
        # A fault row needs no protocol, and a turreted scope with its
        # slots unassigned would refuse one.
        scope = scopes(row.model, protocol=False)
        row.cause(scope)
        try:
            row.call(scope)
        except Exception as raised:  # each offender is named in the one failure
            if not isinstance(raised, row.raised) or (
                row.reason is not None and getattr(raised, 'reason', None) != row.reason
            ):
                wrong.append(
                    f'{row.case}: raised {type(raised).__name__} '
                    f'{getattr(raised, "reason", None)!r}, not {row.raised.__name__} {row.reason!r}'
                )
                continue
            undeclared = _undeclared(row.member, raised)
            if undeclared:
                wrong.append(f'{row.case}: {undeclared}')
            if row.wire is not None:
                route, body = row.wire
                # The fault again, for the wire's call: undone first, as a
                # hold or a failed home holds until it is cleared.
                scope.session.scope.simulation.clear()
                row.cause(scope)
                differs = _wire_matches(scope, route, body(scope), raised)
                if differs:
                    wrong.append(f'{row.case}: {differs}')
        else:
            wrong.append(f'{row.case}: answered with no fault injected')
    assert wrong == [], '\n'.join(wrong)
