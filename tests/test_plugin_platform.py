# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Tests for the plugin platform itself (src/_lumascope/modules/plugins/__init__.py).

Covers:
    - PluginSpec construction + immutability
    - UIRegistry: mount-point validation, duplicate-name rejection
    - PostProcessingRegistry: processor registration + lookup
    - LiveProcessingRegistry: forwards to the scope's frame listeners
    - RESTRegistry: a registration is refused with what the author can do
    - PluginRegistry.all_health(): per-namespace snapshot shape
    - is_version_compatible: a PEP 440 specifier against the host's leading release
    - PluginRegistry.load / unload: discovery + lifecycle (mocked entry points)
"""

from __future__ import annotations

import os
import re
import threading
import types
from unittest.mock import MagicMock, patch

import pytest

import lumascope
from _lumascope.modules.api_surface import IN_PROCESS, fields_of, mark_of
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ArgumentTypeRefusedError,
    PluginNotLoadedError,
    RefusalCause,
)
from _lumascope.modules.notification_center import OutcomeKind, outcome_of
from _lumascope.modules.plugins import (
    PLUGIN_API_LEVEL,
    PluginRegistrationError,
    PluginRegistry,
    PluginSpec,
    ProcessorResult,
    UIMountPoint,
    is_version_compatible,
    why_not_taken,
)
from _lumascope.modules.plugins import (
    LiveProcessingRegistry,
    PostProcessingRegistry,
    RESTRegistry,
    UIRegistry,
)
from _lumascope.modules.plugins.panel import Panel, RunButton, Tab
from _lumascope.modules.scope_session import ScopeSession
from tests.plugin_test_harness import harness_ctx  # noqa: F401


# ---------------------------------------------------------------------------
# PluginSpec
# ---------------------------------------------------------------------------


def _make_spec(name: str = 'demo', version: str = '0.1.0', requires: str = '>=4.0.0') -> PluginSpec:
    return PluginSpec(
        name=name,
        version=version,
        requires_lvp_version=requires,
        description='Demo plugin',
        capabilities=('scope.imaging',),
        author='test',
    )


def test_plugin_spec_is_frozen():
    spec = _make_spec()
    with pytest.raises((AttributeError, Exception)):
        spec.name = 'modified'


def test_plugin_spec_defaults():
    spec = PluginSpec(
        name='x',
        version='0.1.0',
        requires_lvp_version='>=4.0.0',
        description='d',
    )
    assert spec.capabilities == ()
    assert spec.author == ''
    assert spec.url == ''
    assert spec.auto_run_on_protocol_complete is False


def test_plugin_spec_auto_run_opt_in():
    spec = PluginSpec(
        name='x',
        version='0.1.0',
        requires_lvp_version='>=4.0.0',
        description='d',
        auto_run_on_protocol_complete=True,
    )
    assert spec.auto_run_on_protocol_complete is True


def test_the_retired_record_fields_are_refused_where_the_record_is_built():
    """``PluginSpec.subscribes_to`` and ``ProcessorResult.metadata`` are gone
    (plugin API level 59): a plugin still passing either fails where it builds
    the record, not later in the host."""
    with pytest.raises(TypeError, match='subscribes_to'):
        PluginSpec(
            name='x',
            version='0.1.0',
            requires_lvp_version='>=4.0.0',
            description='d',
            subscribes_to=(),
        )
    with pytest.raises(TypeError, match='metadata'):
        ProcessorResult(success=True, metadata={})


def test_the_plugin_contract_is_declared():
    """What the tutorial teaches is API, in process: the session's ``plugins``
    and each namespace's registration members; ``rest.register``, which takes
    a framework router, is outside the contract, and so are the window's widget
    mounts, the Kivy window's alone, which the Qt window replaces: neither the
    ``ui`` namespace nor its ``register`` is published. Removing a frame
    listener is the host's, at unload."""
    taught = {
        'ScopeSession.plugins': ScopeSession.__dict__['plugins'].fget,
        'PostProcessingRegistry.register': PostProcessingRegistry.register,
        'PostProcessingRegistry.names': PostProcessingRegistry.names,
        'PostProcessingRegistry.get': PostProcessingRegistry.get,
        'LiveProcessingRegistry.register': LiveProcessingRegistry.register,
    }
    unmarked = sorted(name for name, member in taught.items() if mark_of(member) != IN_PROCESS)
    assert unmarked == [], unmarked
    assert mark_of(RESTRegistry.register) is None
    assert mark_of(UIRegistry.register) is None
    assert 'ui' not in fields_of(PluginRegistry)
    # The host removes a plugin's listener at unload; a plugin never does.
    assert mark_of(LiveProcessingRegistry.unregister) is None


# ---------------------------------------------------------------------------
# UIRegistry
# ---------------------------------------------------------------------------


def test_ui_register_known_mount(harness_ctx):
    spec = _make_spec(name='ui_demo')
    builder = lambda: MagicMock(name='widget')
    harness_ctx.plugins.ui.register(spec, 'left_sidebar.accordion', builder)
    mounts = harness_ctx.plugins.ui.mounts()
    assert len(mounts) == 1
    name, mp, b = mounts[0]
    assert name == 'ui_demo'
    assert mp == 'left_sidebar.accordion'
    assert b is builder


def test_ui_register_unknown_mount_is_refused_before_anything_registers(harness_ctx):
    spec = _make_spec(name='ui_demo')
    with pytest.raises(ArgumentRefusedError) as exc:
        harness_ctx.plugins.ui.register(spec, 'nonexistent.mount', lambda: None)
    assert exc.value.reason == 'not_offered'
    assert exc.value.offered == ('left_sidebar.accordion',)
    assert harness_ctx.plugins.ui.mounts() == ()


def test_ui_register_duplicate_name_raises(harness_ctx):
    spec = _make_spec(name='dup')
    harness_ctx.plugins.ui.register(spec, 'left_sidebar.accordion', lambda: None)
    with pytest.raises(PluginRegistrationError) as exc:
        harness_ctx.plugins.ui.register(spec, 'left_sidebar.accordion', lambda: None)
    assert "'dup'" in str(exc.value)
    assert "'ui'" in str(exc.value)
    outcome = outcome_of(exc.value)
    assert (outcome.kind, outcome.cause, outcome.reason) == (
        OutcomeKind.REFUSAL,
        RefusalCause.REQUEST,
        'name_taken',
    )


def test_a_registration_refusal_is_caught_as_a_plugin_outcome(harness_ctx):
    # A plugin catches its subject by the published name, as `except
    # lumascope.ConfigError` catches every configuration outcome.
    spec = _make_spec(name='dup')
    harness_ctx.plugins.ui.register(spec, 'left_sidebar.accordion', lambda: None)
    with pytest.raises(lumascope.PluginError) as exc:
        harness_ctx.plugins.ui.register(spec, 'left_sidebar.accordion', lambda: None)
    assert exc.value.reason == 'name_taken'


def test_ui_health_after_register(harness_ctx):
    spec = _make_spec(name='healthy')
    harness_ctx.plugins.ui.register(spec, 'left_sidebar.accordion', lambda: None)
    health = harness_ctx.plugins.ui.health()
    assert health.namespace == 'ui'
    assert len(health.loaded) == 1
    assert health.loaded[0].name == 'healthy'
    assert harness_ctx.plugins.not_loaded() == ()


def test_the_mount_points_are_the_ones_the_host_attaches():
    assert [m.value for m in UIMountPoint] == ['left_sidebar.accordion']


# ---------------------------------------------------------------------------
# PostProcessingRegistry
# ---------------------------------------------------------------------------


def _trivial_processor(input_dir: str, manifest: dict, output_dir: str):
    return ProcessorResult(success=True, outputs=(), message='ok')


def test_post_processing_register_and_get(harness_ctx):
    spec = _make_spec(name='pp_demo')
    harness_ctx.plugins.post_processing.register(spec, _trivial_processor)
    fetched = harness_ctx.plugins.post_processing.get('pp_demo')
    assert fetched is _trivial_processor
    assert harness_ctx.plugins.post_processing.names() == ('pp_demo',)


def test_post_processing_duplicate_name_raises(harness_ctx):
    spec = _make_spec(name='dup_pp')
    harness_ctx.plugins.post_processing.register(spec, _trivial_processor)
    with pytest.raises(PluginRegistrationError):
        harness_ctx.plugins.post_processing.register(spec, _trivial_processor)


def test_a_processor_that_cannot_be_called_is_refused_at_register(harness_ctx):
    spec = _make_spec(name='not_callable')
    with pytest.raises(ArgumentTypeRefusedError) as exc:
        harness_ctx.plugins.post_processing.register(spec, 'not a function')
    assert exc.value.reason == 'wrong_argument_type'
    assert harness_ctx.plugins.post_processing.names() == ()


def test_post_processing_get_missing_returns_none(harness_ctx):
    assert harness_ctx.plugins.post_processing.get('not_registered') is None


def test_post_processing_handlers_returns_spec_processor_pairs(harness_ctx):
    spec_a = _make_spec(name='pp_a')
    spec_b = _make_spec(name='pp_b')
    harness_ctx.plugins.post_processing.register(spec_a, _trivial_processor)
    harness_ctx.plugins.post_processing.register(spec_b, _trivial_processor)
    handlers = harness_ctx.plugins.post_processing.handlers()
    assert len(handlers) == 2
    names = {h[0].name for h in handlers}
    assert names == {'pp_a', 'pp_b'}
    for spec, processor in handlers:
        assert isinstance(spec, PluginSpec)
        assert callable(processor)


# ---------------------------------------------------------------------------
# run_protocol_complete_processors() dispatcher
# ---------------------------------------------------------------------------


def test_an_auto_run_hands_each_opted_in_processor_the_run_and_its_own_made_folder(
    harness_ctx, tmp_path
):
    # The run's folder was once handed over as the output folder too, so a
    # plugin's files landed among the run's and every other plugin's.
    calls = []

    def opted_in(input_dir, manifest, output_dir):
        calls.append(('opted_in', input_dir, manifest, output_dir, os.path.isdir(output_dir)))
        return ProcessorResult(success=True, message='did the work')

    def not_opted_in(input_dir, manifest, output_dir):
        calls.append(('not_opted_in',))
        return ProcessorResult(success=True, message='should not run')

    spec_opt = _make_spec(name='opted')
    # Re-create with auto_run set since _make_spec doesn't take it
    spec_opt = PluginSpec(
        name='opted',
        version='0.1.0',
        requires_lvp_version='>=4.0.0',
        description='d',
        auto_run_on_protocol_complete=True,
    )
    spec_skip = _make_spec(name='skipped')

    harness_ctx.plugins.post_processing.register(spec_opt, opted_in)
    harness_ctx.plugins.post_processing.register(spec_skip, not_opted_in)
    # Loaded, as the session's load records a plugin: only a loaded
    # plugin's processor is handed the folder.
    for name in ('opted', 'skipped'):
        harness_ctx.plugins._track(name, types.ModuleType(name))

    harness_ctx.plugins.run_protocol_complete_processors(
        input_dir=str(tmp_path), manifest={'k': 'v'}, files='written'
    )

    assert calls == [('opted_in', str(tmp_path), {'k': 'v'}, str(tmp_path / 'opted'), True)]


def test_an_auto_run_success_is_logged_with_what_it_made(harness_ctx, caplog, tmp_path):
    """The log names how many files the processor made and the folder they
    share, not each file: a plate's stitch makes thousands."""
    made = tuple(str(tmp_path / 'stitched' / f'tile_{i}.tiff') for i in range(3))

    def stitches(input_dir, manifest, output_dir):
        return ProcessorResult(success=True, outputs=made, message='Stitched 3 tiles.')

    spec = PluginSpec(
        name='stitches',
        version='0.1.0',
        requires_lvp_version='>=4.0.0',
        description='d',
        auto_run_on_protocol_complete=True,
    )
    harness_ctx.plugins.post_processing.register(spec, stitches)
    harness_ctx.plugins._track('stitches', types.ModuleType('stitches'))

    with caplog.at_level('INFO', logger='LVP'):
        harness_ctx.plugins.run_protocol_complete_processors(
            input_dir=str(tmp_path), manifest={}, files='written'
        )

    succeeded = [r.getMessage() for r in caplog.records if 'auto-run succeeded' in r.getMessage()]
    assert succeeded == [
        f'[Plugins ] stitches auto-run succeeded: Stitched 3 tiles. (3 file(s) in {tmp_path / "stitched"})'
    ]


def test_auto_run_dispatcher_swallows_processor_exception(harness_ctx, caplog, tmp_path):
    calls = []

    def boom(input_dir, manifest, output_dir):
        raise RuntimeError('processor exploded')

    def runs_after(input_dir, manifest, output_dir):
        calls.append('runs_after')
        return ProcessorResult(success=True, message='ok')

    spec_a = PluginSpec(
        name='boomer',
        version='0.1.0',
        requires_lvp_version='>=4.0.0',
        description='d',
        auto_run_on_protocol_complete=True,
    )
    spec_b = PluginSpec(
        name='good_citizen',
        version='0.1.0',
        requires_lvp_version='>=4.0.0',
        description='d',
        auto_run_on_protocol_complete=True,
    )
    harness_ctx.plugins.post_processing.register(spec_a, boom)
    harness_ctx.plugins.post_processing.register(spec_b, runs_after)
    for name in ('boomer', 'good_citizen'):
        harness_ctx.plugins._track(name, types.ModuleType(name))

    # Should not raise; runs_after should still execute despite boomer failing.
    harness_ctx.plugins.run_protocol_complete_processors(
        input_dir=str(tmp_path), manifest={}, files='written'
    )

    assert calls == ['runs_after']


def test_auto_run_dispatcher_skips_when_all_opt_out(harness_ctx, tmp_path):
    calls = []

    def proc(input_dir, manifest, output_dir):
        calls.append('ran')
        return ProcessorResult(success=True, message='ok')

    spec = _make_spec(name='not_opted')  # default False
    harness_ctx.plugins.post_processing.register(spec, proc)
    harness_ctx.plugins.run_protocol_complete_processors(
        input_dir=str(tmp_path), manifest={}, files='written'
    )
    assert calls == []


# ---------------------------------------------------------------------------
# LiveProcessingRegistry + RESTRegistry stubs
# ---------------------------------------------------------------------------


def test_live_processing_register_forwards_to_imaging(harness_ctx):
    """register(spec, handler) forwards to scope.imaging.add_frame_listener
    with the plugin name attached."""
    spec = _make_spec(name='live_demo')

    def handler(frame):
        return None

    harness_ctx.plugins.live_processing.register(spec, handler)
    harness_ctx.scope.imaging.add_frame_listener.assert_called_once_with(handler, name='live_demo')
    assert harness_ctx.plugins.live_processing.names() == ('live_demo',)


def test_live_processing_unregister_forwards_to_imaging(harness_ctx):
    """unregister(name) forwards to scope.imaging.remove_frame_listener
    with the original handler."""
    spec = _make_spec(name='live_demo')

    def handler(frame):
        return None

    harness_ctx.plugins.live_processing.register(spec, handler)
    harness_ctx.plugins.live_processing.unregister('live_demo')
    harness_ctx.scope.imaging.remove_frame_listener.assert_called_once_with(handler)
    assert harness_ctx.plugins.live_processing.names() == ()


def test_a_plugin_that_unregisters_its_listener_is_no_longer_listed_as_loaded(sim_scope):
    """After live_processing.unregister(name), the namespace's health no
    longer lists the plugin: it is listed exactly while it is registered."""
    registry = PluginRegistry(sim_scope)
    registry.live_processing.register(_make_spec(name='live_demo'), lambda frame: None)
    registry.live_processing.unregister('live_demo')
    assert registry.live_processing.health().loaded == ()


def test_live_processing_unregister_unknown_name_is_noop(harness_ctx):
    """unregister(name) for an un-registered plugin is a silent no-op."""
    harness_ctx.plugins.live_processing.unregister('not_registered')
    harness_ctx.scope.imaging.remove_frame_listener.assert_not_called()


def test_live_processing_register_duplicate_name_raises(harness_ctx):
    """Re-registering with the same plugin name raises (same shape as
    UI / post_processing registries)."""
    spec = _make_spec(name='live_dup')
    harness_ctx.plugins.live_processing.register(spec, lambda i, t, c: None)
    with pytest.raises(PluginRegistrationError):
        harness_ctx.plugins.live_processing.register(spec, lambda i, t, c: None)


def test_rest_register_is_refused_with_what_the_author_can_do(harness_ctx):
    """The words name the namespaces a plugin serves through instead, and
    point at no document LVP does not ship."""
    spec = _make_spec(name='rest_attempt')
    with pytest.raises(PluginRegistrationError) as exc:
        harness_ctx.plugins.rest.register(spec, MagicMock(name='router'))
    msg = str(exc.value)
    assert 'post_processing, live_processing or ui' in msg
    assert re.search(r'\.md\b', msg) is None, msg
    outcome = outcome_of(exc.value)
    assert (outcome.kind, outcome.cause, outcome.reason) == (
        OutcomeKind.REFUSAL,
        RefusalCause.REQUEST,
        'rest_namespace_reserved',
    )


# ---------------------------------------------------------------------------
# PluginRegistry.all_health
# ---------------------------------------------------------------------------


def test_all_health_returns_every_namespace_in_its_order(harness_ctx):
    h = harness_ctx.plugins.all_health()
    namespaces = [n.namespace for n in h]
    assert namespaces == ['panels', 'ui', 'post_processing', 'live_processing', 'rest']


def test_all_health_initial_state_empty(harness_ctx):
    for ns in harness_ctx.plugins.all_health():
        assert ns.loaded == ()
        assert ns.runtime_failures == ()
    assert harness_ctx.plugins.not_loaded() == ()


# ---------------------------------------------------------------------------
# Version compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'requires,host,expected',
    [
        ('>=4.0.0', '4.0.0', True),
        ('>=4.0.0', '4.0.0-beta8', True),
        ('>=4.0.0', '3.9.9', False),
        ('>=4.1.0', '4.0.0', False),
        ('==4.0.0', '4.0.0', True),
        ('==4.0.0', '4.0.1', False),
        ('<5.0.0', '4.5.0', True),
        ('<5.0.0', '5.0.0', False),
        ('~=4.0.0', '4.0.7', True),
        ('~=4.0.0', '4.5.0', False),
        ('~=4.0.0', '5.0.0', False),
        ('~=4.0', '4.5.0', True),
        ('>=4.0,<5', '4.2.0', True),
        ('>=4.0.0', '4.0.0-beta48', True),
        ('>=4.0.0', '4.0.0-beta (2026-03-19 08:58)', True),
        ('4.0.0', '4.0.0', False),
        ('', '4.0.0', False),
        (',', '4.0.0', False),
        ('  ', '4.0.0', False),
        ('garbage', '4.0.0', False),
        ('>=4.0.0', 'garbage', False),
        ('>=4.0.0', '', False),
    ],
)
def test_is_version_compatible(requires, host, expected):
    assert is_version_compatible(requires, host) is expected


# ---------------------------------------------------------------------------
# load_plugins / unload_plugins
# ---------------------------------------------------------------------------


def _make_plugin_module(
    name: str,
    version: str = '0.1.0',
    requires: str = '>=4.0.0',
    register_raises: bool = False,
    unregister_raises: bool = False,
):
    """Build an in-memory module that looks like a plugin to load_plugins."""
    mod = types.ModuleType(f'fake_plugin_{name}')
    mod.__version__ = version
    mod.spec = PluginSpec(
        name=name,
        version=version,
        requires_lvp_version=requires,
        description=f'fake {name}',
    )
    mod._register_calls = []
    mod._unregister_calls = []

    def register(ctx):
        mod._register_calls.append(ctx)
        if register_raises:
            raise RuntimeError(f'{name} register intentionally failed')
        ctx.plugins.post_processing.register(mod.spec, _trivial_processor)

    def unregister(ctx):
        mod._unregister_calls.append(ctx)
        if unregister_raises:
            raise RuntimeError(f'{name} unregister intentionally failed')

    mod.register = register
    mod.unregister = unregister
    return mod


class _FakeEntryPoint:
    def __init__(self, name: str, module):
        self.name = name
        self._module = module

    def load(self):
        return self._module


def test_load_plugins_with_no_entry_points_loads_only_the_built_ins(harness_ctx):
    with patch('importlib.metadata.entry_points', return_value=[]):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert harness_ctx.plugins.post_processing.names() == ('stitcher',)


def test_load_plugins_registers_a_valid_plugin(harness_ctx):
    mod = _make_plugin_module('valid_pp')
    eps = [_FakeEntryPoint('valid_pp', mod)]
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert len(mod._register_calls) == 1
    assert mod._register_calls[0] is harness_ctx
    assert 'valid_pp' in harness_ctx.plugins.post_processing.names()


def test_load_plugins_skips_version_incompatible(harness_ctx):
    mod = _make_plugin_module('too_new', requires='>=5.0.0')
    eps = [_FakeEntryPoint('too_new', mod)]
    harness_ctx.version = '4.0.0'
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert mod._register_calls == []
    assert 'too_new' in [s.name for s in harness_ctx.plugins.not_loaded()]


@pytest.mark.parametrize(
    ('version', 'reason'),
    [
        ('1.0.5', 'version 1.0.5 is older than the 1.0.6 this LumaViewPro needs'),
        ('bogus', "its version 'bogus' cannot be read, and this LumaViewPro needs 1.0.6 or later"),
    ],
)
def test_load_plugins_refuses_a_plugin_older_than_the_hosts_minimum(harness_ctx, version, reason):
    mod = _make_plugin_module('etaluma_engineering', version=version)
    eps = [_FakeEntryPoint('etaluma_engineering', mod)]
    with (
        patch.dict(
            '_lumascope.modules.plugins.MINIMUM_PLUGIN_VERSIONS', {'etaluma_engineering': '1.0.6'}
        ),
        patch('importlib.metadata.entry_points', return_value=eps),
        patch('_lumascope.modules.plugins.notifications.report_outcome') as report,
    ):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert mod._register_calls == []
    assert 'etaluma_engineering' not in harness_ctx.plugins.post_processing.names()
    report.assert_called_once()
    outcome = report.call_args.args[0]
    assert isinstance(outcome, PluginNotLoadedError)
    assert outcome.reason == 'plugin_not_loaded'
    assert [(f.name, f.message) for f in outcome.failures] == [('etaluma_engineering', reason)]


def test_each_plugin_that_did_not_load_is_one_sentence_whatever_its_message_ends_with(
    harness_ctx,
):
    """A plugin's register() writes its own words: one ending in a period
    and one not each close their sentence with one period, never two."""
    stopped = _make_plugin_module('stopped')
    unstopped = _make_plugin_module('unstopped')

    def raises(words):
        def register(ctx):
            raise RuntimeError(words)

        return register

    stopped.register = raises('its config is missing.')
    unstopped.register = raises('its config is missing')
    eps = [_FakeEntryPoint('stopped', stopped), _FakeEntryPoint('unstopped', unstopped)]
    with (
        patch('importlib.metadata.entry_points', return_value=eps),
        patch('_lumascope.modules.plugins.notifications.report_outcome') as report,
    ):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    report.assert_called_once()
    assert str(report.call_args.args[0]) == (
        'The "stopped" plugin did not load: its register() raised RuntimeError: its config'
        ' is missing. The "unstopped" plugin did not load: its register() raised'
        ' RuntimeError: its config is missing. The rest of LumaViewPro is unaffected.'
    )


def test_a_failed_plugins_own_account_is_one_sentence_whatever_it_ends_with(harness_ctx):
    """A plugin's failure carries its own account (a processor's message)
    as the outcome's last sentence: one period, whether the plugin wrote it."""
    said = {}
    for detail in ('its folder was gone.', 'its folder was gone'):
        with patch('_lumascope.modules.plugins.notifications.report_outcome') as report:
            harness_ctx.plugins.record_runtime_error(
                'stitcher', 'auto_run_on_protocol_complete', detail=detail
            )
        said[detail] = str(report.call_args.args[0]).rsplit(' It said: ', 1)[1]
    assert said == {
        'its folder was gone.': 'its folder was gone.',
        'its folder was gone': 'its folder was gone.',
    }


def test_a_known_plugin_with_no_spec_is_refused_as_older_than_the_hosts_minimum(harness_ctx):
    """Every version of a known plugin at or above its minimum declares a
    PluginSpec, so one found with none is older than the minimum and is told
    so, not called something that is not a LumaViewPro plugin. The shape is
    the engineering plugin up to 1.0.185: its spec import from the old layout
    failed inside a try and left spec None."""
    mod = types.ModuleType('etaluma_engineering')
    mod.spec = None
    mod.register = lambda ctx: None
    eps = [_FakeEntryPoint('etaluma_engineering', mod)]
    with (
        patch.dict(
            '_lumascope.modules.plugins.MINIMUM_PLUGIN_VERSIONS', {'etaluma_engineering': '1.0.6'}
        ),
        patch('importlib.metadata.entry_points', return_value=eps),
        patch('_lumascope.modules.plugins.notifications.report_outcome') as report,
    ):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    report.assert_called_once()
    outcome = report.call_args.args[0]
    assert [(f.name, f.message) for f in outcome.failures] == [
        ('etaluma_engineering', 'it is older than the 1.0.6 this LumaViewPro needs')
    ]


@pytest.mark.parametrize('version', ['1.0.6', '1.1.0'])
def test_load_plugins_loads_a_plugin_at_or_above_the_hosts_minimum(harness_ctx, version):
    mod = _make_plugin_module('etaluma_engineering', version=version)
    eps = [_FakeEntryPoint('etaluma_engineering', mod)]
    with (
        patch.dict(
            '_lumascope.modules.plugins.MINIMUM_PLUGIN_VERSIONS', {'etaluma_engineering': '1.0.6'}
        ),
        patch('importlib.metadata.entry_points', return_value=eps),
    ):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert len(mod._register_calls) == 1
    assert 'etaluma_engineering' in harness_ctx.plugins.post_processing.names()


def test_a_plugin_that_needs_a_higher_api_level_is_refused_before_its_register(harness_ctx):
    """The level is the module's ``PLUGIN_API_LEVEL_NEEDED``: one above the
    host's is not registered, and the person is told both levels."""
    mod = _make_plugin_module('too_new')
    mod.PLUGIN_API_LEVEL_NEEDED = PLUGIN_API_LEVEL + 1
    with patch('importlib.metadata.entry_points', return_value=[_FakeEntryPoint('too_new', mod)]):
        harness_ctx.plugins.load(harness_ctx, '4.1.0', no_engineering=False)
    assert mod._register_calls == []
    assert [(f.name, f.version, f.message) for f in harness_ctx.plugins.not_loaded()] == [
        (
            'too_new',
            '0.1.0',
            f'it needs plugin API level {PLUGIN_API_LEVEL + 1}, '
            f'and this LumaViewPro has {PLUGIN_API_LEVEL}',
        )
    ]


def test_a_plugin_the_host_is_high_enough_for_loads(harness_ctx):
    """At the host's own level, and with no level stated, a plugin loads."""
    at_the_level = _make_plugin_module('at_the_level')
    at_the_level.PLUGIN_API_LEVEL_NEEDED = PLUGIN_API_LEVEL
    states_none = _make_plugin_module('states_none')
    eps = [
        _FakeEntryPoint('at_the_level', at_the_level),
        _FakeEntryPoint('states_none', states_none),
    ]
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.1.0', no_engineering=False)
    assert harness_ctx.plugins.not_loaded() == ()
    assert {'at_the_level', 'states_none'} <= set(harness_ctx.plugins.post_processing.names())


def test_a_level_that_is_no_whole_number_is_that_plugins_refusal_alone(harness_ctx):
    """A level written as text cannot be compared: its plugin is refused by
    name and the next one still loads."""
    mistyped = _make_plugin_module('mistyped')
    mistyped.PLUGIN_API_LEVEL_NEEDED = '330'
    good = _make_plugin_module('good')
    eps = [_FakeEntryPoint('mistyped', mistyped), _FakeEntryPoint('good', good)]
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.1.0', no_engineering=False)
    assert [(f.name, f.message) for f in harness_ctx.plugins.not_loaded()] == [
        ('mistyped', "its PLUGIN_API_LEVEL_NEEDED is '330', which is not a whole number")
    ]
    assert 'good' in harness_ctx.plugins.post_processing.names()


def test_a_build_is_told_what_a_person_would_read_at_startup(harness_ctx):
    """``why_not_taken`` answers, with no session and nothing registered, the
    words ``load`` records for the same module: too old, too new for the
    version, too new for the level, no spec, no register; None for one it takes."""
    too_old = _make_plugin_module('etaluma_engineering', version='1.0.5')
    needs_a_release = _make_plugin_module('needs_a_release', requires='>=5.0.0')
    needs_a_level = _make_plugin_module('needs_a_level')
    needs_a_level.PLUGIN_API_LEVEL_NEEDED = PLUGIN_API_LEVEL + 1
    no_spec = types.ModuleType('no_spec')
    no_register = _make_plugin_module('no_register')
    del no_register.register
    taken = _make_plugin_module('taken')
    found = {
        'etaluma_engineering': too_old,
        'needs_a_release': needs_a_release,
        'needs_a_level': needs_a_level,
        'no_spec': no_spec,
        'no_register': no_register,
        'taken': taken,
    }
    eps = [_FakeEntryPoint(name, mod) for name, mod in found.items()]
    with (
        patch.dict(
            '_lumascope.modules.plugins.MINIMUM_PLUGIN_VERSIONS', {'etaluma_engineering': '1.0.6'}
        ),
        patch('importlib.metadata.entry_points', return_value=eps),
    ):
        asked = {name: why_not_taken(mod, name, '4.1.0') for name, mod in found.items()}
        assert [mod for mod in found.values() if getattr(mod, '_register_calls', [])] == []
        harness_ctx.plugins.load(harness_ctx, '4.1.0', no_engineering=False)
    assert asked.pop('taken') is None
    assert None not in asked.values()
    assert asked == {f.name: f.message for f in harness_ctx.plugins.not_loaded()}


def test_load_plugins_continues_past_register_failure(harness_ctx):
    bad = _make_plugin_module('bad', register_raises=True)
    good = _make_plugin_module('good')
    eps = [_FakeEntryPoint('bad', bad), _FakeEntryPoint('good', good)]
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert 'good' in harness_ctx.plugins.post_processing.names()
    assert 'bad' not in harness_ctx.plugins.post_processing.names()
    # Failed plugin's unregister was called for cleanup attempt
    assert len(bad._unregister_calls) == 1


def test_a_plugin_whose_register_raises_after_registering_leaves_nothing_registered(
    harness_ctx, sim_scope
):
    """A plugin reported as not loaded has nothing registered: what its
    register() registered before it raised is not mounted, not handed a
    run's folder, not called on a frame, and not listed as loaded."""
    harness_ctx.scope = sim_scope
    harness_ctx.plugins = PluginRegistry(sim_scope)
    mod = _make_plugin_module('half_loaded')
    frames_seen = []

    def register(ctx):
        ctx.plugins.panels.register(
            mod.spec,
            Panel('Half', (Tab('Main', (RunButton('go', 'Go', lambda inputs: None),)),)),
        )
        ctx.plugins.ui.register(mod.spec, 'left_sidebar.accordion', lambda: None)
        ctx.plugins.post_processing.register(mod.spec, _trivial_processor)
        ctx.plugins.live_processing.register(mod.spec, frames_seen.append)
        raise RuntimeError('half_loaded register failed after registering')

    mod.register = register
    with patch(
        'importlib.metadata.entry_points', return_value=[_FakeEntryPoint('half_loaded', mod)]
    ):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)

    plugins = harness_ctx.plugins
    assert [r.name for r in plugins.not_loaded()] == ['half_loaded']
    assert plugins.panels.panels == ()
    assert plugins.ui.mounts() == ()
    assert 'half_loaded' not in plugins.post_processing.names()
    assert plugins.live_processing.names() == ()
    for health in plugins.all_health():
        assert 'half_loaded' not in [s.name for s in health.loaded], health.namespace
    # Frames still flow -- a listener of the test's own sees three -- and
    # none of them reaches the failed plugin's.
    seen_at_load = len(frames_seen)
    three = threading.Event()
    control = []

    def control_listener(frame):
        control.append(frame)
        if len(control) >= 3:
            three.set()

    sim_scope.imaging.add_frame_listener(control_listener)
    try:
        assert three.wait(timeout=5.0), 'the simulated camera delivered no frames'
    finally:
        sim_scope.imaging.remove_frame_listener(control_listener)
    assert len(frames_seen) == seen_at_load
    assert len(mod._unregister_calls) == 1


def test_a_failed_register_under_a_taken_name_leaves_the_holders_registration(harness_ctx):
    """An installed plugin that claims the built-in stitcher's name is
    loaded first; the built-in's register then raises name_taken, and taking
    back what the built-in registered leaves the installed one's processor."""
    installed = _make_plugin_module('stitcher')
    processor = _trivial_processor
    installed.register = lambda ctx: ctx.plugins.post_processing.register(installed.spec, processor)
    with patch(
        'importlib.metadata.entry_points', return_value=[_FakeEntryPoint('stitcher', installed)]
    ):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert harness_ctx.plugins.post_processing.get('stitcher') is processor
    assert [r.name for r in harness_ctx.plugins.not_loaded()] == ['stitcher']


def test_load_plugins_skips_module_without_spec(harness_ctx):
    mod = types.ModuleType('no_spec_plugin')
    mod.__version__ = '0.1.0'
    mod.register = lambda ctx: None
    # No mod.spec attribute.
    eps = [_FakeEntryPoint('no_spec_plugin', mod)]
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    assert harness_ctx.plugins.post_processing.names() == ('stitcher',)


def test_unload_plugins_calls_unregister_in_reverse_order(harness_ctx):
    call_order = []

    def make_tracking(name):
        mod = types.ModuleType(f'track_{name}')
        mod.__version__ = '0.1.0'
        mod.spec = PluginSpec(
            name=name,
            version='0.1.0',
            requires_lvp_version='>=4.0.0',
            description='tracking',
        )
        mod.register = lambda ctx: None
        mod.unregister = lambda ctx: call_order.append(name)
        return mod

    a, b, c = make_tracking('a'), make_tracking('b'), make_tracking('c')
    eps = [_FakeEntryPoint('a', a), _FakeEntryPoint('b', b), _FakeEntryPoint('c', c)]
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    harness_ctx.plugins.unload(harness_ctx)
    assert call_order == ['c', 'b', 'a']


def test_unload_plugins_swallows_unregister_failure(harness_ctx):
    bad = _make_plugin_module('bad_unload', unregister_raises=True)
    good = _make_plugin_module('good_unload')
    eps = [_FakeEntryPoint('bad', bad), _FakeEntryPoint('good', good)]
    with patch('importlib.metadata.entry_points', return_value=eps):
        harness_ctx.plugins.load(harness_ctx, '4.0.0', no_engineering=False)
    # Should not raise even though bad.unregister will throw.
    harness_ctx.plugins.unload(harness_ctx)
    assert len(bad._unregister_calls) == 1
    assert len(good._unregister_calls) == 1


def test_unload_removes_a_plugins_frame_listener_without_its_unregister(sim_scope):
    """The host removes a plugin's frame listener at unload: a plugin's own
    unregister does not, and the listener is no longer listed."""
    registry = PluginRegistry(sim_scope)
    host = types.SimpleNamespace(plugins=registry)
    mod = types.ModuleType('fake_plugin_live_unload')
    mod.__version__ = '0.1.0'
    mod.spec = _make_spec(name='live_unload')
    mod.register = lambda ctx: ctx.plugins.live_processing.register(mod.spec, lambda frame: None)
    mod.unregister = lambda ctx: None
    with patch('importlib.metadata.entry_points', return_value=[_FakeEntryPoint('live', mod)]):
        registry.load(host, '4.0.0', no_engineering=False)
    assert [s.name for s in registry.live_processing.health().loaded] == ['live_unload']

    registry.unload(host)

    assert registry.live_processing.health().loaded == ()


class TestAttributeException:
    """attribute_exception names the plugin whose code appears in a
    traceback, so the app-level crash guard can contain plugin
    exceptions (popup + log, app continues) while non-plugin crashes
    keep their normal loud failure path. One bad plugin button handler
    must never take down the host.
    """

    def _make_plugin_module(self, tmp_path, pkg_name):
        import sys
        import textwrap

        pkg_dir = tmp_path / pkg_name
        pkg_dir.mkdir()
        (pkg_dir / '__init__.py').write_text(
            textwrap.dedent("""
            def boom():
                raise RuntimeError('plugin blew up')
            """)
        )
        sys.path.insert(0, str(tmp_path))
        try:
            import importlib

            return importlib.import_module(pkg_name)
        finally:
            sys.path.remove(str(tmp_path))

    def test_names_plugin_for_plugin_frame(self, tmp_path):
        import sys

        from _lumascope.modules.plugins import PluginRegistry

        module = self._make_plugin_module(tmp_path, 'fake_bench_plugin')
        registry = PluginRegistry(object())  # a stand-in by design: no scope member is reached
        registry._track('fake-bench-plugin', module)

        try:
            module.boom()
        except RuntimeError:
            tb = sys.exc_info()[2]
            assert registry.attribute_exception(tb) == 'fake-bench-plugin'

    def test_none_for_non_plugin_frame(self):
        import sys

        from _lumascope.modules.plugins import PluginRegistry

        registry = PluginRegistry(object())  # a stand-in by design: no scope member is reached
        try:
            raise RuntimeError('host code failure')
        except RuntimeError:
            tb = sys.exc_info()[2]
            assert registry.attribute_exception(tb) is None

    def test_none_when_no_plugins_loaded(self, tmp_path):
        import sys

        from _lumascope.modules.plugins import PluginRegistry

        module = self._make_plugin_module(tmp_path, 'fake_unloaded_plugin')
        # nothing tracked; a stand-in scope by design: no scope member is reached
        registry = PluginRegistry(object())
        try:
            module.boom()
        except RuntimeError:
            tb = sys.exc_info()[2]
            assert registry.attribute_exception(tb) is None
