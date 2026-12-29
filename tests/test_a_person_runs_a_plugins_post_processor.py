# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's post-processor, run on a folder with values by a person or a client.

The contract is ``PostProcessingAPI.processors``' and ``start_processor``'s,
with the description ``PostProcessingRegistry.register`` judges: a plugin
that described a post-processor is listed with its controls; a start checks
the values before anything is queued, is admitted as a build is, and writes
into a new folder of its own; how it ended is decided once, a failure first.
Every plugin here is loaded through the session's own discovery, on a
simulated session.
"""

from __future__ import annotations

import pathlib
import threading
import types
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    PanelRunStoppedError,
    PathRefusedError,
    PluginFailedError,
    PluginRunRefusedError,
    PostProcessingRefusedError,
    PostProcessingStoppedError,
)
from _lumascope.modules.plugins import (
    PluginRegistrationError,
    PluginRegistry,
    PluginsToLoad,
    PluginSpec,
    ProcessorResult,
)
from _lumascope.modules.plugins.panel import Check, Choice, Facts, NumberField, TextField
from _lumascope.modules.plugins.processor import PostProcessor
from _lumascope.rest.app import build_app
from tests.test_a_build_does_not_start_while_the_scope_is_busy import FLOOR_BYTES, _the_drive_has
from tests.test_composite_run_e2e import headless_settings, open_composite_session
from tests.test_run_refusal_contract import _a_closed_batch_still_writing
from tests.test_the_session_hosts_the_plugins import (
    _drain_lane,
    _EntryPoint,
    _recording_processor,
    _run_protocol,
)

_WAIT_S = 30

_CONTROLS = (
    NumberField('sigma', 'Sigma', default=1.5),
    NumberField('count', 'Count', integer=True),
    Choice('mode', 'Mode', ('fast', 'best'), 'fast'),
    TextField('note', 'Note'),
    Check('invert', 'Invert'),
)


def _spec(name: str, *, auto_run: bool = False) -> PluginSpec:
    return PluginSpec(
        name=name,
        version='1.0.0',
        requires_lvp_version='>=4.0.0',
        description=name,
        auto_run_on_protocol_complete=auto_run,
    )


def _load(session, *, auto_run=False, **processors):
    """Load a plugin per keyword, named for it, that registers its value."""
    eps = []
    for name, processor in processors.items():
        module = types.ModuleType(f'postproc_plugin_{name}')
        module.spec = _spec(name, auto_run=auto_run)
        module.register = lambda ctx, spec=module.spec, processor=processor: (
            ctx.plugins.post_processing.register(spec, processor)
        )
        eps.append(_EntryPoint(module))
    with patch('importlib.metadata.entry_points', return_value=eps):
        session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)
    assert not session.plugin_health.not_loaded


def _writes_its_values(inputs) -> ProcessorResult:
    made = inputs.output_folder / 'values.txt'
    made.write_text(repr(inputs.values), encoding='utf-8')
    return ProcessorResult(success=True, outputs=(str(made),), message='Wrote the values.')


def _failures(session) -> list[tuple[str, str]]:
    (health,) = [ns for ns in session.plugin_health.namespaces if ns.namespace == 'post_processing']
    return [(failure.hook, failure.message) for failure in health.runtime_failures]


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / 'images'
    folder.mkdir()
    return folder


# ---------------------------------------------------------------------------
# The description
# ---------------------------------------------------------------------------


def test_a_malformed_description_is_refused_at_register_saying_why():
    def process(inputs):
        return ProcessorResult(success=True)

    cases = {
        'key_empty': (TextField('', 'N'),),
        'key_taken': (TextField('n', 'N'), Check('n', 'C')),
        'option_repeated': (Choice('c', 'C', ('a', 'a'), 'a'),),
        'default_not_offered': (Choice('c', 'C', ('a', 'b'), 'z'),),
        'default_not_a_number': (NumberField('n', 'N', default=float('nan')),),
        'default_not_a_number, a fraction': (NumberField('n', 'N', integer=True, default=2.5),),
        'not_a_control': (Facts(lambda session: ()),),
    }
    names = {'name_not_a_folder': 'a/b', 'name_not_a_folder, a parent': '..'}
    registry = PluginRegistry(None).post_processing
    given = {case: (f'plugin{i}', controls) for i, (case, controls) in enumerate(cases.items())}
    given |= {case: (name, ()) for case, name in names.items()}

    wrong = []
    for case, (name, controls) in given.items():
        try:
            registry.register(_spec(name), PostProcessor('Title', process, controls))
        except PluginRegistrationError as refused:
            if refused.reason != case.split(',')[0]:
                wrong.append((case, refused.reason))
        else:
            wrong.append((case, 'registered'))
    assert not wrong
    assert registry.names() == ()


def test_only_a_described_plugin_is_listed_with_its_title_button_and_controls(sim_session):
    before = sim_session.post_processing.processors
    _load(
        sim_session,
        described=PostProcessor('Blur', _writes_its_values, _CONTROLS, button='Blur a Folder...'),
        plain=_recording_processor(),
    )

    (listed,) = sim_session.post_processing.processors

    assert before == ()
    assert (listed.plugin_name, listed.title, listed.button, listed.controls) == (
        'described',
        'Blur',
        'Blur a Folder...',
        _CONTROLS,
    )
    assert [control.kind for control in listed.controls] == [
        'number',
        'number',
        'choice',
        'text',
        'checkbox',
    ]


# ---------------------------------------------------------------------------
# A start
# ---------------------------------------------------------------------------


def test_each_run_is_handed_its_checked_values_and_writes_into_a_folder_of_its_own(
    sim_session, images
):
    """Two settings tried on one folder: the second run leaves the first's files as they were."""
    _load(sim_session, blur=PostProcessor('Blur', _writes_its_values, _CONTROLS))
    start = sim_session.post_processing.start_processor

    typed = {'sigma': ' 2.5 ', 'count': '3', 'mode': 'best', 'note': ' hi ', 'invert': True}
    first = start('blur', images, values=typed).result(_WAIT_S)
    saved_first = sim_session.last_save_folder
    start('blur', images).result(_WAIT_S)

    assert first.message == 'Wrote the values.'
    assert saved_first == images / 'blur'
    assert sim_session.last_save_folder == images / 'blur_001'
    assert (images / 'blur' / 'values.txt').read_text(encoding='utf-8') == repr(
        {'sigma': 2.5, 'count': 3, 'mode': 'best', 'note': 'hi', 'invert': True}
    )
    assert (images / 'blur_001' / 'values.txt').read_text(encoding='utf-8') == repr(
        {'sigma': 1.5, 'count': None, 'mode': 'fast', 'note': '', 'invert': False}
    )


def test_a_value_its_control_cannot_take_is_refused_naming_its_box_and_nothing_is_made(
    sim_session, images
):
    _load(sim_session, blur=PostProcessor('Blur', _writes_its_values, _CONTROLS))
    cases = [
        ('blur', {'sigma': 'abc'}, 'not_a_number', 'Sigma'),
        ('blur', {'sigma': ''}, 'not_a_number', 'Sigma'),
        ('blur', {'count': '2.5'}, 'not_a_number', 'Count'),
        ('blur', {'mode': 'z'}, 'not_offered', 'Mode'),
        ('blur', {'elsewhere': '1'}, 'not_offered', 'a key of values'),
        ('another', {}, 'not_offered', 'plugin_name'),
    ]
    wrong = []
    for name, values, reason, box in cases:
        with pytest.raises(ArgumentRefusedError) as refused:
            sim_session.post_processing.start_processor(name, images, values=values)
        if (refused.value.reason, refused.value.argument) != (reason, box):
            wrong.append((values, refused.value))
    _drain_lane(sim_session)

    assert not wrong
    assert list(images.iterdir()) == []


def test_a_session_with_no_plugins_and_an_unloaded_plugin_are_refused_at_the_call(
    sim_session, images
):
    start = sim_session.post_processing.start_processor
    with pytest.raises(ArgumentRefusedError) as none_loaded:
        start('blur', images)
    _load(sim_session, blur=PostProcessor('Blur', _writes_its_values))
    sim_session.unload_plugins()

    with pytest.raises(PluginRunRefusedError) as unloaded:
        start('blur', images)

    assert none_loaded.value.reason == 'not_offered'
    assert unloaded.value.reason == 'plugin_unloaded'


def test_it_is_refused_as_a_build_is_while_the_host_is_needed_or_the_drive_is_full(
    sim_session, images, monkeypatch
):
    _load(sim_session, blur=PostProcessor('Blur', _writes_its_values))

    def reason() -> str:
        with pytest.raises(PostProcessingRefusedError) as refused:
            sim_session.post_processing.start_processor('blur', images).result(_WAIT_S)
        return refused.value.reason

    with sim_session.diagnostic_claim():
        held = reason()
    # A stand-in by design: a closed batch whose write never runs is the
    # simulator's only drain that stays open; the session's close waits on
    # it, so the runner gets its own batch back.
    runner = sim_session._sequenced_capture_runner
    own_batch, runner._write_batch = runner._write_batch, _a_closed_batch_still_writing()
    try:
        writing = reason()
    finally:
        runner._write_batch = own_batch
    _the_drive_has(monkeypatch, FLOOR_BYTES - 1)

    assert (held, writing, reason()) == ('scope_held', 'files_writing', 'disk_space_insufficient')
    assert list(images.iterdir()) == []


def test_a_chosen_folder_that_is_not_there_or_takes_no_folder_is_refused_naming_it(
    sim_session, images
):
    _load(sim_session, blur=PostProcessor('Blur', _writes_its_values))
    start = sim_session.post_processing.start_processor

    with pytest.raises(PathRefusedError) as missing:
        start('blur', images / 'missing').result(_WAIT_S)
    # a stand-in by design: a read-only share is not one every host can make.
    with (
        patch.object(pathlib.Path, 'mkdir', side_effect=PermissionError(13, 'Permission denied')),
        pytest.raises(PostProcessingRefusedError) as read_only,
    ):
        start('blur', images).result(_WAIT_S)

    assert missing.value.reason == 'path_not_found'
    assert read_only.value.reason == 'capture_location_unusable'
    assert str(images) in str(read_only.value)
    assert 'Permission denied' in str(read_only.value)


# ---------------------------------------------------------------------------
# How it ends
# ---------------------------------------------------------------------------


def _raise(outcome):
    raise outcome


def _stopped_after_one_file(then):
    """A processor that writes one file, waits for its stop, and ends by ``then``; and its events."""
    wrote = threading.Event()
    stopped = threading.Event()

    def process(inputs):
        (inputs.output_folder / 'sub').mkdir()
        (inputs.output_folder / 'sub' / 'one.txt').write_text('1', encoding='utf-8')
        wrote.set()
        stopped.wait(_WAIT_S)
        assert inputs.is_stopping
        return then()

    return process, wrote, stopped


def test_a_stop_ends_it_as_stopped_counting_its_files_and_the_next_build_runs(sim_session, images):
    """However the plugin ends for its stop: what it made is read from its folder, not its answer."""
    ends = {
        'answers': lambda: ProcessorResult(success=True),
        'raises': lambda: _raise(PanelRunStoppedError('raises', 'Blur')),
    }
    plugins = {name: _stopped_after_one_file(then) for name, then in ends.items()}
    _load(
        sim_session,
        after=PostProcessor('After', _writes_its_values),
        **{name: PostProcessor('Blur', process) for name, (process, _, _) in plugins.items()},
    )

    for name, (_process, wrote, stopped) in plugins.items():
        operation = sim_session.post_processing.start_processor(name, images)
        assert wrote.wait(_WAIT_S)
        operation.stop()
        stopped.set()
        with pytest.raises(PostProcessingStoppedError) as ended:
            operation.result(_WAIT_S)
        assert ended.value.produced_paths == (str(images / name / 'sub' / 'one.txt'),)
        assert '1 output(s) were saved' in str(ended.value)
        assert sim_session.last_save_folder == images / name

    after = sim_session.post_processing.start_processor('after', images).result(_WAIT_S)
    assert after.success
    assert _failures(sim_session) == []


def test_a_failure_after_a_stop_is_told_as_the_failure_in_the_plugins_words(sim_session, images):
    process, wrote, stopped = _stopped_after_one_file(
        lambda: ProcessorResult(success=False, message='the disk exploded')
    )
    _load(sim_session, blur=PostProcessor('Blur', process))

    operation = sim_session.post_processing.start_processor('blur', images)
    assert wrote.wait(_WAIT_S)
    operation.stop()
    stopped.set()
    with pytest.raises(PluginFailedError) as failed:
        operation.result(_WAIT_S)

    said = str(failed.value)
    assert 'the disk exploded' in said
    assert 'asked to stop' in said
    assert f'1 file(s) it wrote are in {images / "blur"}' in said


def test_each_way_a_plugin_fails_is_told_once_and_kept_in_its_health(
    sim_session, images, center_posts
):
    ways = {
        'raises': (lambda inputs: _raise(ValueError('no such filter')), 'no such filter'),
        'exits': (lambda inputs: _raise(SystemExit(2)), '2'),
        'says_so': (lambda inputs: ProcessorResult(success=False, message='too dark'), 'too dark'),
        'answers_none': (lambda inputs: None, 'returned NoneType, not a ProcessorResult'),
    }
    _load(sim_session, **{name: PostProcessor('Blur', way) for name, (way, _) in ways.items()})

    for name, (_way, words) in ways.items():
        label = f'RUN_{name}'
        request = sim_session.start_request(
            lambda name=name: sim_session.post_processing.start_processor(name, images),
            label=label,
        )
        failed = request.result(timeout=_WAIT_S).exception(timeout=_WAIT_S)
        assert isinstance(failed, PluginFailedError), (name, failed)
        assert (failed.plugin_name, failed.hook) == (name, 'processor')
        assert words in str(failed)
        assert center_posts.wait_for(lambda post, label=label: post.category == f'UI:{label}', 5)

    assert [len([p for p in center_posts if f'"{name}"' in p.detail]) for name in ways] == [1] * 4
    failures = _failures(sim_session)
    assert [hook for hook, _ in failures] == ['processor'] * 4
    assert all(words in said for (_, said), (_, words) in zip(failures, ways.values(), strict=True))
    # Nothing was written, so no run leaves a folder.
    assert list(images.iterdir()) == []


def test_an_lvp_outcome_the_plugin_raises_is_raised_as_itself(sim_session, images):
    """A processor that asks for a build the folder cannot give: the person reads that refusal."""

    def process(inputs):
        sim_session.post_processing.zproject(inputs.input_folder)

    _load(sim_session, blur=PostProcessor('Blur', process))

    raised = sim_session.post_processing.start_processor('blur', images).exception(_WAIT_S)

    assert isinstance(raised, PostProcessingRefusedError), raised
    assert _failures(sim_session) == []


def test_a_bad_progress_figure_is_dropped_told_once_and_never_ends_the_run(sim_session, images):
    told = []

    def process(inputs):
        for figure in (40, float('nan'), 150):
            inputs.progress(figure, f'at {figure}')
        return ProcessorResult(success=True)

    _load(sim_session, blur=PostProcessor('Blur', process))

    result = sim_session.post_processing.start_processor(
        'blur', images, on_progress=lambda percent, status: told.append((percent, status))
    ).result(_WAIT_S)

    assert told == [(40, 'at 40'), (40, 'at nan'), (40, 'at 150')]
    assert [hook for hook, _ in _failures(sim_session)] == ['processor_progress']
    assert result.message == 'Done.', 'an empty message would leave a blank notice'


# ---------------------------------------------------------------------------
# After a protocol, and over REST
# ---------------------------------------------------------------------------


def test_a_described_plugin_that_opted_in_runs_after_a_protocol_with_its_defaults(tmp_path):
    seen = []

    def process(inputs):
        seen.append((inputs.manifest['run_dir'], inputs.output_folder, inputs.is_stopping))
        return _writes_its_values(inputs)

    with open_composite_session(headless_settings(tmp_path)) as (session, runner):
        _load(session, auto_run=True, blur=PostProcessor('Blur', process, _CONTROLS))
        run, _files = _run_protocol(runner, tmp_path)
        _drain_lane(session)
        run_dir = run.progress().run_dir

    assert seen == [(str(run_dir), run_dir / 'blur', False)]
    assert "'sigma': 1.5" in (run_dir / 'blur' / 'values.txt').read_text(encoding='utf-8')


def test_a_rest_client_lists_them_starts_one_with_values_and_reads_its_result(sim_session, images):
    _load(sim_session, blur=PostProcessor('Blur', _writes_its_values, _CONTROLS))

    with TestClient(build_app(sim_session)) as client:
        (listed,) = client.get('/api/v1/post_processing/processors').json()
        body = {'plugin_name': 'blur', 'folder': 'images', 'values': {'sigma': 'x'}}
        start = '/api/v1/post_processing/start_processor'
        refused = client.post(start, json=body)
        body['values'] = {'sigma': 3}
        job = client.post(start, json=body).json()
        job = client.get(f'/api/v1/jobs/{job["id"]}', headers={'Prefer': f'wait={_WAIT_S}'}).json()

    assert [c['kind'] for c in listed['controls']] == [c.kind for c in _CONTROLS]
    assert (refused.status_code, refused.json()['reason']) == (422, 'not_a_number')
    assert job['status'] == 'completed', job
    assert job['result']['message'] == 'Wrote the values.'
    assert "'sigma': 3.0" in (images / 'blur' / 'values.txt').read_text(encoding='utf-8')
