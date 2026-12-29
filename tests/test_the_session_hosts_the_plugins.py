# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The session hosts the plugins, so every host gets the same plugins and the same runs.

The plugin registry used to live on the GUI's application context. The GUI
discovered the plugins, handed each the context, and passed the session two
callbacks back into it. The one thing that ran a post-processing plugin
after a protocol was the Run button's handler, so a protocol started over
REST, from a script or by a plugin never ran one, and it ran on the GUI's
thread inside the run's own delivery. Engineering mode split the same way:
the engineering plugin turned on the context's flag, never the session's.

Now a host asks the session for plugins, the session hands each plugin
itself, and a Full Protocol from any starter hands its folder to the
opted-in processors on the post-processing lane once its images and its
hyperstack build are done.
"""

from __future__ import annotations

import datetime
import os
import threading
import types
import warnings
from unittest.mock import patch

import pandas as pd
import pytest

from _lumascope.modules.exceptions import ProtocolRunRefusedError

import _lumascope.modules.image_mode as image_mode
from _lumascope.modules.caller import Caller
from _lumascope.modules.live_work import SessionLifecycle
import _lumascope.modules.stack_builder as stack_builder
from _lumascope.modules.plugins import (
    ENGINEERING_PLUGIN,
    PluginsToLoad,
    PluginSpec,
    ProcessorResult,
)
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.scope_session import ScopeSession
from tests.test_a_late_write_records_its_frame import _step
from tests.settings_fixtures import complete_settings
from tests.test_composite_run_e2e import headless_settings, open_composite_session, single_run_dir
from tests.protocol_fixtures import protocol_of

WAIT_S = 60.0


class _EntryPoint:
    def __init__(self, module):
        self.name = module.spec.name
        self._module = module

    def load(self):
        return self._module


def _plugin(name, *, processor=None, auto_run=False, on_register=None):
    """A plugin module that records what the host calls it with."""
    module = types.ModuleType(f'fake_plugin_{name}')
    module.spec = PluginSpec(
        name=name,
        version='0.1.0',
        requires_lvp_version='>=4.0.0',
        description=name,
        auto_run_on_protocol_complete=auto_run,
    )
    module.calls = []

    def register(ctx):
        module.calls.append(('register', ctx))
        if processor is not None:
            ctx.plugins.post_processing.register(module.spec, processor)
        if on_register is not None:
            on_register(ctx)

    def unregister(ctx):
        module.calls.append(('unregister', ctx))

    module.register = register
    module.unregister = unregister
    return module


def _load(session, *modules):
    with patch('importlib.metadata.entry_points', return_value=[_EntryPoint(m) for m in modules]):
        session._load_plugins(PluginsToLoad.ALL)


def _recording_processor():
    """A processor that records each call, the thread it ran on and whether its output folder was there."""
    calls = []
    called = threading.Event()

    def processor(input_dir, manifest, output_dir):
        calls.append(
            (
                input_dir,
                dict(manifest),
                threading.current_thread().name,
                output_dir,
                os.path.isdir(output_dir),
            )
        )
        called.set()
        return ProcessorResult(success=True, message='done')

    processor.calls = calls
    processor.called = called
    return processor


def _one_scan_protocol(name='P1'):
    """A Full Protocol whose duration ends it after its first scan."""
    return protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame([_step(name, 0, x=20.0, gain=1.0)]),
            'period': datetime.timedelta(minutes=1.0),
            'duration': datetime.timedelta(seconds=1.0),
            'labware_id': '6 well microplate',
            'file_name_prefix': '',
            'tiling': '1x1',
        },
    )


def _drain_lane(session):
    """Return once everything put on the post-processing lane before now has run."""
    from _lumascope.modules.sequential_io_executor import IOTask

    session.post_processing.lane.call(IOTask(action=lambda: None), 'test.drain', WAIT_S)


def _run_protocol(runner, tmp_path, *, sequenced_format='TIFF'):
    runner.session.set_setting('image_output_format.run', sequenced_format)
    run = runner.start_protocol(
        protocol=_one_scan_protocol(),
        parent_dir=str(tmp_path / 'runs'),
    )
    files = run.files.result(timeout=WAIT_S)
    assert files is not None, 'the run never finished its files'
    return run, files


class TestAFullProtocolRunsTheOptedInProcessors:
    def test_a_protocol_hands_its_folder_and_the_plugins_own_folder_on_once(self, tmp_path):
        opted_in = _recording_processor()
        not_opted_in = _recording_processor()
        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            _load(
                session,
                _plugin('opted_in', processor=opted_in, auto_run=True),
                _plugin('not_opted_in', processor=not_opted_in),
            )
            run, files = _run_protocol(runner, tmp_path)
            assert opted_in.called.wait(WAIT_S), 'the opted-in processor never ran'
            _drain_lane(session)

        assert files.status == 'written'
        assert len(opted_in.calls) == 1
        input_dir, manifest, thread_name, output_dir, output_made = opted_in.calls[0]
        assert input_dir == str(run.progress().run_dir)
        # Its own folder inside the run's, made before the call: the run's
        # folder was once handed over as the output folder too.
        assert (output_dir, output_made) == (os.path.join(input_dir, 'opted_in'), True)
        assert manifest['trigger_source'] == Caller.API, "a run no host stamped is a script's"
        assert manifest['protocol_name'] == 'unsaved_protocol.tsv', 'a protocol with no file'
        assert thread_name.startswith('POSTPROC'), thread_name
        assert not_opted_in.calls == []

    def test_back_to_back_protocols_each_hand_on_their_own_folder(self, tmp_path):
        opted_in = _recording_processor()
        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            _load(session, _plugin('opted_in', processor=opted_in, auto_run=True))
            first, _files = _run_protocol(runner, tmp_path)
            # A run is refused while the lane has work, its predecessor's
            # hand-off included, so the second starts once the lane is idle:
            # the condition the refusal reads, which no event signals.
            assert opted_in.called.wait(WAIT_S), 'the first protocol was not handed on'
            for _ in range(int(WAIT_S / 0.05)):
                if not session.post_processing.has_work():
                    break
                threading.Event().wait(0.05)
            second, _files = _run_protocol(runner, tmp_path)
            _drain_lane(session)
            for _ in range(int(WAIT_S / 0.05)):
                if len(opted_in.calls) == 2:
                    break
                threading.Event().wait(0.05)

        assert sorted(call[0] for call in opted_in.calls) == sorted(
            [str(first.progress().run_dir), str(second.progress().run_dir)]
        )

    def test_a_scan_hands_nothing_on(self, tmp_path):
        opted_in = _recording_processor()
        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            _load(session, _plugin('opted_in', processor=opted_in, auto_run=True))
            scan = runner.start_single_scan(
                protocol=_one_scan_protocol(), parent_dir=str(tmp_path / 'runs')
            )
            assert scan.files.result(timeout=WAIT_S) is not None
            # The positive barrier: a Full Protocol after the scan is handed
            # on, so a hand-off the scan owed would have come first.
            protocol, _files = _run_protocol(runner, tmp_path)
            assert opted_in.called.wait(WAIT_S), 'the protocol after the scan was not handed on'
            _drain_lane(session)

        assert [call[0] for call in opted_in.calls] == [str(protocol.progress().run_dir)]

    def test_a_session_without_plugins_runs_its_protocol(self, tmp_path):
        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            assert session.plugins is None
            _run, files = _run_protocol(runner, tmp_path)

        assert files.status == 'written'

    def test_a_processor_that_raises_is_reported_and_the_next_still_runs(self, tmp_path):
        def raises(*_args):
            raise RuntimeError('the processor broke')

        after = _recording_processor()
        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            _load(
                session,
                _plugin('a_raises', processor=raises, auto_run=True),
                _plugin('b_after', processor=after, auto_run=True),
            )
            with patch.object(session.plugins, 'record_runtime_error') as recorded:
                _run_protocol(runner, tmp_path)
                assert after.called.wait(WAIT_S), 'the processor after the failure never ran'
                _drain_lane(session)

        assert [c.args[:2] for c in recorded.call_args_list] == [
            ('a_raises', 'auto_run_on_protocol_complete')
        ]

    def test_the_processor_runs_after_the_hyperstack_build(self, tmp_path, monkeypatch):
        build_ended = threading.Event()
        real_load = stack_builder.StackBuilder.load_folder

        def _load_then_say(self, *args, **kwargs):
            try:
                return real_load(self, *args, **kwargs)
            finally:
                build_ended.set()

        monkeypatch.setattr(stack_builder.StackBuilder, 'load_folder', _load_then_say)
        seen_build_ended = []

        def processor(*_args):
            seen_build_ended.append(build_ended.is_set())
            return ProcessorResult(success=True, message='done')

        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            _load(session, _plugin('after_build', processor=processor, auto_run=True))
            _run_protocol(runner, tmp_path, sequenced_format=image_mode.OutputFormat.HYPERSTACK)
            _drain_lane(session)
            deadline = threading.Event()
            for _ in range(int(WAIT_S / 0.05)):
                if seen_build_ended:
                    break
                deadline.wait(0.05)

        assert seen_build_ended == [True]

    def test_a_run_no_plugin_asked_for_puts_nothing_on_the_lane(self, tmp_path, monkeypatch):
        """With no processor opted in, a finished protocol saving its images
        is doing that alone: "Post-processing the protocol's images" was
        listed beside it for work that did not exist."""
        from tests.test_a_runs_unwritten_images_are_counted_when_given_up import _hold_saves

        release, started, _saved = _hold_saves(monkeypatch)
        try:
            with open_composite_session(headless_settings(tmp_path)) as (session, runner):
                _load(session, _plugin('by_hand', processor=_recording_processor()))
                run = runner.start_protocol(
                    protocol=_one_scan_protocol(), parent_dir=str(tmp_path / 'runs')
                )
                run.result(timeout=WAIT_S)
                assert started.acquire(timeout=WAIT_S), 'the save never began'
                doing = [item.kind for item in session.live_work.work]
                release.set()
                run.files.result(timeout=WAIT_S)
        finally:
            release.set()

        assert doing == ['run_files']

    def test_the_run_does_not_wait_for_its_processors(self, tmp_path):
        release = threading.Event()
        started = threading.Event()

        def held(*_args):
            started.set()
            release.wait(WAIT_S)
            return ProcessorResult(success=True, message='done')

        try:
            with open_composite_session(headless_settings(tmp_path)) as (session, runner):
                _load(session, _plugin('held', processor=held, auto_run=True))
                # The run's files are done while its processor is still held
                # (the helper waits for them); the next run waits for the
                # processor, as for any build on the lane: a capture and a
                # build never overlap.
                _run_protocol(runner, tmp_path)
                assert started.wait(WAIT_S), 'the processor never started'
                with pytest.raises(ProtocolRunRefusedError) as refused:
                    runner.start_single_scan(
                        protocol=_one_scan_protocol('P2'), parent_dir=str(tmp_path / 'runs')
                    )
                assert refused.value.reason == 'post_processing_running'
                release.set()
                _drain_lane(session)
        finally:
            release.set()


class TestOnlyALoadedPluginIsHandedTheFolder:
    def _registry_with(self, *modules):
        from tests.plugin_test_harness import _make_ctx

        host = _make_ctx()
        with patch(
            'importlib.metadata.entry_points', return_value=[_EntryPoint(m) for m in modules]
        ):
            host.plugins.load(host, '4.0.0', no_engineering=False)
        return host

    def test_an_unloaded_plugins_processor_is_not_run(self, tmp_path):
        processor = _recording_processor()
        host = self._registry_with(_plugin('unloaded', processor=processor, auto_run=True))
        first, second = str(tmp_path / '1'), str(tmp_path / '2')
        # The positive control: loaded, it is handed the folder.
        host.plugins.run_protocol_complete_processors(first, {}, 'written')
        assert len(processor.calls) == 1

        host.plugins.unload(host)
        host.plugins.run_protocol_complete_processors(second, {}, 'written')

        assert [call[0] for call in processor.calls] == [first]

    def test_a_plugin_whose_register_failed_is_not_run(self, tmp_path):
        processor = _recording_processor()

        def fail_after_registering(ctx):
            raise RuntimeError('register broke after the processor was in')

        host = self._registry_with(
            _plugin('half', processor=processor, auto_run=True, on_register=fail_after_registering)
        )
        assert 'half' in [p.name for p in host.plugins.not_loaded()]

        host.plugins.run_protocol_complete_processors(str(tmp_path), {}, 'written')

        assert processor.calls == []

    def test_a_run_whose_images_did_not_all_save_is_handed_on_as_incomplete(
        self, tmp_path, monkeypatch
    ):
        import _lumascope.modules.protocol_image_writer as protocol_image_writer

        def _fail(scope, **kwargs):
            raise OSError('the save drive went away')

        monkeypatch.setattr(protocol_image_writer, 'save_image', _fail)
        processor = _recording_processor()
        handed = []
        handed_on = threading.Event()
        with open_composite_session(headless_settings(tmp_path)) as (session, runner):
            _load(session, _plugin('opted_in', processor=processor, auto_run=True))
            real = session.plugins.run_protocol_complete_processors

            def _spy(input_dir, manifest, files):
                handed.append(files)
                real(input_dir, manifest, files)
                handed_on.set()

            monkeypatch.setattr(session.plugins, 'run_protocol_complete_processors', _spy)
            run = runner.start_protocol(
                protocol=_one_scan_protocol(), parent_dir=str(tmp_path / 'runs')
            )
            files = run.files.result(timeout=WAIT_S)
            assert files is not None and files.status == 'incomplete'
            assert handed_on.wait(WAIT_S), 'the run was never handed on'

        assert handed == ['incomplete']
        assert processor.calls == []


class TestTheSessionIsThePluginsHost:
    def test_a_plugin_is_handed_the_session(self, tmp_path):
        plugin = _plugin('host')
        with open_composite_session(headless_settings(tmp_path)) as (session, _runner):
            _load(session, plugin)
            assert plugin.calls == [('register', session)]

    def test_health_is_the_registrys_once_plugins_load(self, tmp_path):
        with open_composite_session(headless_settings(tmp_path)) as (session, _runner):
            assert session.plugin_health is None
            _load(session, _plugin('healthy'))
            loaded = [s.name for ns in session.plugin_health.namespaces for s in ns.loaded]
            assert 'stitcher' in loaded

    def test_unload_tells_each_plugin_once_and_shutdown_unloads(self, tmp_path):
        unloaded_by_host = _plugin('by_host')
        unloaded_by_shutdown = _plugin('by_shutdown')
        with open_composite_session(headless_settings(tmp_path)) as (session, _runner):
            _load(session, unloaded_by_host)
            session.unload_plugins()
            session.unload_plugins()
        with open_composite_session(headless_settings(tmp_path)) as (session, _runner):
            _load(session, unloaded_by_shutdown)

        assert [c[0] for c in unloaded_by_host.calls] == ['register', 'unregister']
        assert [c[0] for c in unloaded_by_shutdown.calls] == ['register', 'unregister']

    def test_a_built_in_that_fails_to_register_is_reported(self, tmp_path, monkeypatch):
        from _lumascope.modules.plugins.builtin import stitcher_plugin

        def _raises(ctx):
            raise RuntimeError('the built-in broke')

        monkeypatch.setattr(stitcher_plugin, 'register', _raises)
        with open_composite_session(headless_settings(tmp_path)) as (session, _runner):
            _load(session)
            assert 'stitcher' in [p.name for p in session.plugins.not_loaded()]


class TestOneEngineeringMode:
    def test_a_plugin_that_turns_engineering_mode_on_turns_it_on_for_the_session(self, tmp_path):
        def turn_on(session):
            session.set_engineering_mode(True)

        settings = headless_settings(tmp_path)
        # Where a still is saved: the one key a still reads that a run does not.
        settings['separate_folder_per_channel'] = False
        with open_composite_session(settings) as (session, runner):
            assert session.engineering_mode is False
            _load(session, _plugin('engineering', on_register=turn_on))
            runner.run_composite(parent_dir=str(tmp_path / 'runs'))
            token = f'Slot{session.scope.motion.turret_status.slot}'
            still = session.manual_capture.start_save_still(
                bullseye=False, crosshairs=False
            ).result(timeout=WAIT_S)

        frames = sorted(p.name for p in single_run_dir(tmp_path / 'runs').glob('*.tiff'))
        assert frames, 'the run wrote no frames'
        for name in frames:
            assert token in name, f'{name} carries no turret position; expected {token}'
        assert token in still[0].file.name, f'{still[0].file.name} carries no turret position'

    def test_the_application_context_holds_no_engineering_flag(self):
        from _lumascope.modules.app_context import AppContext

        with pytest.raises(TypeError):
            AppContext(engineering_mode=True)


class TestNoEngineering:
    def test_the_engineering_plugin_is_left_out_as_if_not_installed(self, tmp_path):
        """A host that asks for all but the engineering plugin never imports it: no version check, no register, no report, nothing in health;
        another installed plugin still loads."""
        imported = []

        class _Imported(_EntryPoint):
            def load(self):
                imported.append(self.name)
                return super().load()

        engineering = _plugin(ENGINEERING_PLUGIN)
        other = _plugin('other')
        heard = []
        live = tmp_path / 'live'
        live.mkdir()
        entry_points = [_Imported(engineering), _Imported(other)]
        with patch('importlib.metadata.entry_points', return_value=entry_points):
            session = ScopeSession.create(
                complete_settings(live_folder=str(live)),
                simulate=True,
                outcome_listener=heard.append,
                plugins=PluginsToLoad.ALL_BUT_ENGINEERING,
            )
        try:
            health = session.plugin_health
            named = [s.name for ns in health.namespaces for s in ns.loaded]
            named += [p.name for p in session.plugins.not_loaded()]
            assert imported == ['other']
            assert engineering.calls == []
            assert ENGINEERING_PLUGIN not in named
            assert not [o for o in heard if ENGINEERING_PLUGIN in str(getattr(o, 'title', ''))]
            assert other.calls == [('register', session)]
        finally:
            session.shutdown()


def _discovering(*modules):
    return patch('importlib.metadata.entry_points', return_value=[_EntryPoint(m) for m in modules])


class TestPluginsAskedForAtBringUp:
    def test_create_returns_with_them_loaded_after_the_scope_is_up(self, tmp_path):
        found_up = []
        plugin = _plugin(
            'asked',
            on_register=lambda ctx: found_up.append(ctx.scope.motion.axis_limits('Z').max_um > 0),
        )
        steps = []

        with _discovering(plugin):
            session = ScopeSession.create(
                complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                plugins='all',
                on_progress=lambda percent, step: steps.append((percent, step)),
            )
        try:
            assert plugin.calls == [('register', session)]
            assert found_up == [True]
            assert steps[-1] == (75.0, 'Loading the plugins'), steps
        finally:
            session.shutdown()

    def test_a_session_nobody_asked_plugins_for_has_none(self, tmp_path):
        plugin = _plugin('unasked')

        with _discovering(plugin):
            session = ScopeSession.create(
                complete_settings(live_folder=str(tmp_path)), simulate=True
            )
        try:
            assert session.plugins is None
            assert plugin.calls == []
        finally:
            session.shutdown()

    def test_a_raise_no_plugin_catch_takes_closes_the_session_and_writes_no_settings_file(
        self, tmp_path
    ):
        """A plugin that ends the program as it loads: the one loaded before it is unloaded, and
        the settings file is not written, as for any create that raises."""

        def exits(_ctx):
            raise SystemExit(3)

        loaded = _plugin('loaded')
        settings_file = tmp_path / 'current.json'

        with (
            _discovering(loaded, _plugin('exits', on_register=exits)),
            pytest.raises(SystemExit),
        ):
            ScopeSession.create(
                complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                settings_file=str(settings_file),
                plugins='all',
            )

        (_, session), (last, _) = loaded.calls
        assert last == 'unregister'
        assert session.live_work.lifecycle == SessionLifecycle.CLOSED
        assert not settings_file.exists()


class TestTheDeprecatedLoadPlugins:
    def test_it_still_loads_them_and_warns_at_its_callers_line(self, tmp_path):
        plugin = _plugin('by_the_old_call')
        session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
        try:
            with _discovering(plugin), pytest.warns(FutureWarning, match='5.0.0') as warned:
                session.load_plugins()
            assert plugin.calls == [('register', session)]
            assert [w.filename for w in warned] == [__file__]
        finally:
            session.shutdown()

    def test_a_bring_up_that_loads_them_warns_nobody(self, tmp_path):
        with _discovering(), warnings.catch_warnings():
            warnings.simplefilter('error', FutureWarning)
            session = ScopeSession.create(
                complete_settings(live_folder=str(tmp_path)), simulate=True, plugins='all'
            )
        session.shutdown()


def test_a_session_loads_its_plugins_once(tmp_path):
    """A second load would register every plugin again; it is refused, for good."""
    from _lumascope.modules.exceptions import AlreadyStartedError, RefusalCause

    plugin = _plugin('once')
    session = ScopeSession.create(complete_settings(), simulate=True)
    try:
        _load(session, plugin)
        with pytest.raises(AlreadyStartedError) as refused:
            _load(session, plugin)
        session.unload_plugins()
        with pytest.raises(AlreadyStartedError):
            _load(session, plugin)
    finally:
        session.shutdown()

    assert (refused.value.reason, refused.value.cause) == ('plugins_loaded', RefusalCause.REQUEST)
    assert isinstance(refused.value, RuntimeError), 'still what it was documented as'
    assert [call[0] for call in plugin.calls].count('register') == 1


def test_the_registry_itself_refuses_a_second_load(tmp_path):
    """``session.plugins`` is the ctx every plugin holds: its own ``load``,
    called again, is refused as the session's is, and no plugin is
    registered twice or reported as not loaded."""
    from _lumascope.modules.exceptions import AlreadyStartedError

    plugin = _plugin('once')
    session = ScopeSession.create(complete_settings(), simulate=True)
    try:
        _load(session, plugin)
        with (
            patch('importlib.metadata.entry_points', return_value=[_EntryPoint(plugin)]),
            pytest.raises(AlreadyStartedError) as refused,
        ):
            session.plugins.load(session, '4.0.0', no_engineering=False)
        not_loaded = session.plugin_health.not_loaded
    finally:
        session.shutdown()

    assert refused.value.reason == 'plugins_loaded'
    assert [call[0] for call in plugin.calls].count('register') == 1
    assert not_loaded == ()
