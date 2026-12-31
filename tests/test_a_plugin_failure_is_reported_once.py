# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every way a plugin fails is reported once, by the plugin's name.

A plugin is separately versioned and may not be ours, so the host catches
its failure and carries on. Whether it failed to load or failed after
loading, the failure goes through one of the registry's two recorders,
which keep it for diagnostics, and reaches the one reporter: one log
record carrying the plugin's own traceback, and one notice under its
class's title whose words name the plugin. Discovery reports once, when it
ends, naming every plugin that did not load, so plugins failing together
are not merged into one notice that names only the first.

The main loop's handler that catches a plugin's raise also decides LVP's
own: reported once the start has finished, an exit before then. Its tests
are here because its body runs only through this file's harness.
"""

from __future__ import annotations

import logging
import types
from unittest.mock import patch

import pytest

from _lumascope.modules.exceptions import PluginFailedError, PluginNotLoadedError
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.plugins import PluginSpec, ProcessorResult
from tests.plugin_test_harness import harness_ctx  # noqa: F401 -- pytest fixture


@pytest.fixture
def outcome_records(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog


def _faults(caplog):
    return [r for r in caplog.records if r.name == 'LVP.outcomes' and r.levelno == logging.ERROR]


def _plugin_logger_errors(caplog):
    return [r for r in caplog.records if r.name == 'LVP' and r.levelno >= logging.WARNING]


class _EntryPoint:
    def __init__(self, name, module=None, raises=None):
        self.name = name
        self._module = module
        self._raises = raises

    def load(self):
        if self._raises is not None:
            raise self._raises
        return self._module


def _module(name, *, requires='>=4.0.0', register=None, spec=True, **spec_kw):
    mod = types.ModuleType(f'fake_plugin_{name}')
    mod.__version__ = '0.1.0'
    if spec:
        mod.spec = PluginSpec(
            name=name,
            version='0.1.0',
            requires_lvp_version=requires,
            description=f'fake {name}',
            **spec_kw,
        )
    if register is not None:
        mod.register = register
    return mod


def _load(ctx, *eps):
    with patch('importlib.metadata.entry_points', return_value=list(eps)):
        ctx.plugins.load(ctx, '4.0.0', no_engineering=False)


def _assert_one_report(center_posts, caplog, kind, plugin, *, cause=None):
    assert [(n.severity, n.title) for n in center_posts] == [(Severity.ERROR, kind.title)]
    assert f'"{plugin}"' in center_posts[0].detail, center_posts[0].detail
    faults = _faults(caplog)
    assert len(faults) == 1, [r.getMessage() for r in faults]
    reported = faults[0].exc_info[1]
    assert isinstance(reported, kind)
    if cause is not None:
        # Discovery's one report chains every plugin's own exception.
        chained = reported.__cause__
        causes = chained.exceptions if isinstance(chained, BaseExceptionGroup) else (chained,)
        assert cause in causes
        assert cause.__traceback__ is not None
    assert _plugin_logger_errors(caplog) == [], 'a second log line beside the report'


# ---------------------------------------------------------------------------
# At load
# ---------------------------------------------------------------------------


def test_a_plugin_that_cannot_be_imported_is_reported(harness_ctx, center_posts, outcome_records):
    boom = ImportError('no module named numpy2')
    try:
        raise boom
    except ImportError:
        pass
    _load(harness_ctx, _EntryPoint('broken_import', raises=boom))

    _assert_one_report(
        center_posts,
        outcome_records,
        PluginNotLoadedError,
        'broken_import',
        cause=boom,
    )
    assert 'broken_import' in [s.name for s in harness_ctx.plugins.not_loaded()]


def test_a_package_that_is_not_a_plugin_is_reported(harness_ctx, center_posts, outcome_records):
    _load(harness_ctx, _EntryPoint('not_a_plugin', _module('not_a_plugin', spec=False)))

    _assert_one_report(center_posts, outcome_records, PluginNotLoadedError, 'not_a_plugin')
    assert 'PluginSpec' in center_posts[0].detail


def test_a_plugin_for_another_version_is_reported(harness_ctx, center_posts, outcome_records):
    mod = _module('too_new', requires='>=5.0.0', register=lambda ctx: None)
    _load(harness_ctx, _EntryPoint('too_new', mod))

    _assert_one_report(center_posts, outcome_records, PluginNotLoadedError, 'too_new')
    assert '>=5.0.0' in center_posts[0].detail and '4.0.0' in center_posts[0].detail
    assert 'too_new' in [s.name for s in harness_ctx.plugins.not_loaded()]


def test_a_plugin_with_no_register_is_reported(harness_ctx, center_posts, outcome_records):
    _load(harness_ctx, _EntryPoint('no_register', _module('no_register')))

    _assert_one_report(center_posts, outcome_records, PluginNotLoadedError, 'no_register')


def test_a_plugin_whose_register_raises_is_reported(harness_ctx, center_posts, outcome_records):
    boom = RuntimeError('register exploded')

    def register(ctx):
        raise boom

    _load(harness_ctx, _EntryPoint('bad_register', _module('bad_register', register=register)))

    _assert_one_report(
        center_posts,
        outcome_records,
        PluginNotLoadedError,
        'bad_register',
        cause=boom,
    )
    assert 'register exploded' in center_posts[0].detail


def test_two_plugins_failing_together_are_one_notice_naming_both(harness_ctx, center_posts):
    _load(
        harness_ctx,
        _EntryPoint('alpha', raises=ImportError('a')),
        _EntryPoint('beta', raises=ImportError('b')),
    )

    assert [n.title for n in center_posts] == ['Plugin Not Loaded']
    assert '"alpha"' in center_posts[0].detail and '"beta"' in center_posts[0].detail


def test_a_discovery_that_raises_still_reports_what_did_not_load(harness_ctx, center_posts):
    def _load_one_then_break(module, found_as, host, host_version):
        raise RuntimeError('discovery broke')

    with (
        patch.object(harness_ctx.plugins, '_load_one', _load_one_then_break),
        pytest.raises(RuntimeError, match='discovery broke'),
    ):
        _load(harness_ctx, _EntryPoint('alpha', raises=ImportError('a')), _EntryPoint('beta'))

    assert [n.title for n in center_posts] == ['Plugin Not Loaded']
    assert '"alpha"' in center_posts[0].detail


# ---------------------------------------------------------------------------
# After load
# ---------------------------------------------------------------------------


def _loaded_post_processor(ctx, name, processor, **spec_kw):
    """A plugin registered into the post_processing namespace and tracked as loaded."""
    mod = _module(name, **spec_kw)
    ctx.plugins.post_processing.register(mod.spec, processor)
    ctx.plugins._track(name, mod)
    return mod


def _raised(exc):
    try:
        raise exc
    except type(exc) as caught:
        return caught


@pytest.mark.parametrize('hook', ['ui_event', 'mount'])
def test_a_ui_crash_or_a_failed_mount_is_reported(harness_ctx, center_posts, outcome_records, hook):
    _loaded_post_processor(harness_ctx, 'crashy', lambda *a: None)
    boom = _raised(ValueError('handler bug'))

    harness_ctx.plugins.record_runtime_error('crashy', hook, boom)

    _assert_one_report(center_posts, outcome_records, PluginFailedError, 'crashy', cause=boom)
    failures = harness_ctx.plugins.post_processing.health().runtime_failures
    assert [(f.plugin_name, f.hook, f.exc_type) for f in failures] == [
        ('crashy', hook, 'ValueError')
    ]


def test_a_plugin_in_two_namespaces_has_each_failure_recorded_in_the_namespace_it_happened_in(
    harness_ctx,
):
    """Each hook names its namespace: a failure is recorded where it happened,
    not in the first namespace that holds the plugin."""
    from _lumascope.modules.plugins.panel import Panel, RunButton, Tab

    plugins = harness_ctx.plugins
    panel = Panel('P', (Tab('Main', (RunButton('go', 'Go', lambda inputs: None),)),))
    plugins.panels.register(_module('drawn').spec, panel)
    plugins.ui.register(_module('drawn').spec, 'left_sidebar.accordion', lambda: None)
    _loaded_post_processor(harness_ctx, 'processed', lambda *a: None)
    plugins.ui.register(_module('processed').spec, 'left_sidebar.accordion', lambda: None)

    for name, hook in (
        ('drawn', 'mount'),
        ('drawn', 'facts'),
        ('processed', 'mount'),
        ('processed', 'auto_run_on_protocol_complete'),
    ):
        plugins.record_runtime_error(name, hook, RuntimeError(hook))

    recorded = {
        ns.namespace: [(f.plugin_name, f.hook) for f in ns.runtime_failures]
        for ns in plugins.all_health()
    }
    assert recorded == {
        'panels': [('drawn', 'facts')],
        'ui': [('drawn', 'mount'), ('processed', 'mount')],
        'post_processing': [('processed', 'auto_run_on_protocol_complete')],
        'live_processing': [],
        'rest': [],
    }


def test_a_plugin_in_no_namespace_is_still_reported(harness_ctx, center_posts, outcome_records):
    harness_ctx.plugins._track('homeless', _module('homeless'))

    harness_ctx.plugins.record_runtime_error('homeless', 'unregister', RuntimeError('no namespace'))

    assert [n.title for n in center_posts] == ['Plugin Error']
    assert '"homeless"' in center_posts[0].detail


def _run_complete(ctx, tmp_path):
    ctx.plugins.run_protocol_complete_processors(str(tmp_path), {}, 'written')


def test_a_post_run_processor_that_raises_is_reported(
    harness_ctx, center_posts, outcome_records, tmp_path
):
    boom = RuntimeError('processor bug')

    def processor(*_):
        raise boom

    _loaded_post_processor(harness_ctx, 'auto_bad', processor, auto_run_on_protocol_complete=True)
    _run_complete(harness_ctx, tmp_path)

    _assert_one_report(center_posts, outcome_records, PluginFailedError, 'auto_bad', cause=boom)


def test_a_post_run_processor_returning_the_wrong_type_is_reported(
    harness_ctx, center_posts, outcome_records, tmp_path
):
    _loaded_post_processor(
        harness_ctx, 'auto_wrong', lambda *_: 'done', auto_run_on_protocol_complete=True
    )
    _run_complete(harness_ctx, tmp_path)

    _assert_one_report(center_posts, outcome_records, PluginFailedError, 'auto_wrong')
    assert 'str' in center_posts[0].detail


def test_a_post_run_processor_reporting_failure_is_shown_in_its_words(
    harness_ctx, center_posts, outcome_records, tmp_path
):
    _loaded_post_processor(
        harness_ctx,
        'auto_failed',
        lambda *_: ProcessorResult(success=False, message='no tiles found in the run folder'),
        auto_run_on_protocol_complete=True,
    )
    _run_complete(harness_ctx, tmp_path)

    _assert_one_report(center_posts, outcome_records, PluginFailedError, 'auto_failed')
    assert 'no tiles found in the run folder' in center_posts[0].detail


def test_a_post_run_processor_that_succeeds_is_not_reported(harness_ctx, center_posts, tmp_path):
    _loaded_post_processor(
        harness_ctx,
        'auto_ok',
        lambda *_: ProcessorResult(success=True, message='stitched'),
        auto_run_on_protocol_complete=True,
    )
    _run_complete(harness_ctx, tmp_path)

    assert center_posts == []


# ---------------------------------------------------------------------------
# The host's two catch sites hand the failure to the recorder
# ---------------------------------------------------------------------------


def test_a_plugin_that_never_loaded_is_in_no_namespace(harness_ctx, center_posts, outcome_records):
    # A plugin is filed under a namespace by registering, which this one
    # never did: its record is the registry's own, not the ui namespace's.
    _load(harness_ctx, _EntryPoint('no_register', _module('no_register')))

    not_loaded = harness_ctx.plugins.not_loaded()
    assert [entry.name for entry in not_loaded] == ['no_register']
    assert not_loaded[0].message
    for health in harness_ctx.plugins.all_health():
        assert 'no_register' not in [status.name for status in health.loaded]
