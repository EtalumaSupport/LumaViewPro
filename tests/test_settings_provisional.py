# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An unreadable current.json must not cost the user their configuration.

current.json is the only copy of what a user actually had set. When it
cannot be read the app comes up on the shipped template -- and that
template is then sitting in the same dict that gets written back to
current.json on a 300 s timer and again at exit. Left alone, a corrupt
file therefore becomes a destroyed configuration within five minutes of
the next session with hardware attached.

So the file is not touched until a human says so. Until then the app runs
on defaults and refuses to save over it. The rename that follows a
"start over" choice keeps the original bytes: support can often read a
configuration out of a file the app could not.

The direction of the popup's two buttons is load-bearing rather than
cosmetic. show_confirmation_popup treats a programmatic or lifecycle
dismiss as CANCEL, so cancel has to be the branch that changes nothing;
if the destructive branch sat there, a dialog closed by anything other
than a person would rename the user's file.
"""

import json
import logging
import os

import pytest

from _lumascope.modules import settings_init
from _lumascope.modules.exceptions import InstallationFileError
from tests.stock_channels import LED0


@pytest.fixture
def appdata(tmp_path):
    """A settings directory whose current.json is recognisably the user's."""
    data = tmp_path / 'data'
    data.mkdir()
    repo_template = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data',
        'settings.json',
    )
    with open(repo_template, encoding='utf-8') as f:
        template = json.load(f)
    with open(data / 'settings.json', 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=4)

    user = dict(template)
    user['live_folder'] = '/the-users-own-folder'
    with open(data / 'current.json', 'w', encoding='utf-8') as f:
        json.dump(user, f, indent=4)
    return tmp_path


def _set_aside(loaded: dict):
    """What the load of ``loaded`` set aside, as ``(path, reason)``, or None."""
    return settings_init.take_set_aside(loaded)


def _session_on(settings: dict, tmp_path):
    from _lumascope.modules.scope_session import ScopeSession

    return ScopeSession.create(
        settings,
        simulate=True,
        settings_file=str(tmp_path / 'the_sessions.json'),
    )


def _break(appdata, how):
    current = appdata / 'data' / 'current.json'
    if how == 'unparseable':
        with open(current, 'w', encoding='utf-8') as f:
            f.write('{"live_folder": "/the-users-own-folder",,,')
    elif how == 'missing_required':
        with open(current, encoding='utf-8') as f:
            loaded = json.load(f)
        del loaded['microscope']
        with open(current, 'w', encoding='utf-8') as f:
            json.dump(loaded, f)
    elif how == 'toplevel_list':
        with open(current, 'w', encoding='utf-8') as f:
            json.dump(['not', 'a', 'settings', 'object'], f)
    return current


class TestTheFileSurvives:
    @pytest.mark.parametrize('how', ['unparseable', 'missing_required', 'toplevel_list'])
    def test_load_leaves_the_users_file_untouched(self, appdata, how, caplog):
        current = _break(appdata, how)
        before = current.read_bytes()

        loaded = settings_init.load_lvp_settings(__import__('logging').getLogger('t'), str(appdata))

        assert current.read_bytes() == before
        assert _set_aside(loaded) is not None

    @pytest.mark.parametrize('how', ['unparseable', 'missing_required', 'toplevel_list'])
    def test_app_comes_up_on_the_template(self, appdata, how):
        _break(appdata, how)
        loaded = settings_init.load_lvp_settings(__import__('logging').getLogger('t'), str(appdata))
        # The user's marker is gone -- that is the whole hazard, and why
        # saving is refused until they are told.
        assert loaded['live_folder'] != '/the-users-own-folder'

    def test_a_healthy_file_is_not_provisional(self, appdata):
        loaded = settings_init.load_lvp_settings(__import__('logging').getLogger('t'), str(appdata))
        assert _set_aside(loaded) is None
        assert loaded['live_folder'] == '/the-users-own-folder'

    def test_a_second_load_does_not_inherit_the_verdict(self, appdata):
        log = __import__('logging').getLogger('t')
        _break(appdata, 'unparseable')
        assert _set_aside(settings_init.load_lvp_settings(log, str(appdata))) is not None

        # Repair it and load again: the verdict must not carry over, or the
        # app would refuse to save forever after one bad startup.
        with open(appdata / 'data' / 'settings.json', encoding='utf-8') as f:
            healthy = f.read()
        with open(appdata / 'data' / 'current.json', 'w', encoding='utf-8') as f:
            f.write(healthy)
        assert _set_aside(settings_init.load_lvp_settings(log, str(appdata))) is None


class TestRetiring:
    @pytest.mark.slow
    def test_retire_renames_and_preserves_the_bytes(self, appdata, tmp_path):
        current = _break(appdata, 'unparseable')
        original = current.read_bytes()
        loaded = settings_init.load_lvp_settings(__import__('logging').getLogger('t'), str(appdata))
        session = _session_on(loaded, tmp_path)
        try:
            retired = session.retire_set_aside_settings()

            assert session.bring_up_record.settings_set_aside is None
        finally:
            session.shutdown()

        assert retired is not None
        assert not os.path.exists(current)
        with open(retired, 'rb') as f:
            assert f.read() == original

    @pytest.mark.slow
    def test_retire_is_a_no_op_when_nothing_was_rejected(self, appdata, tmp_path):
        loaded = settings_init.load_lvp_settings(__import__('logging').getLogger('t'), str(appdata))
        session = _session_on(loaded, tmp_path)
        try:
            assert session.retire_set_aside_settings() is None
        finally:
            session.shutdown()


class TestShapeValidation:
    """settings.json is the schema, because it cannot drift from itself.

    149 places in the app index into these dicts without checking. That
    structure has to be true by the time any of them runs, which makes it
    a load-time concern rather than 149 guards.
    """

    def _load(self, appdata):
        """What the load set aside, as ``(path, reason)``, or None."""
        return _set_aside(
            settings_init.load_lvp_settings(__import__('logging').getLogger('t'), str(appdata))
        )

    def _write_current(self, appdata, mutate):
        current = appdata / 'data' / 'current.json'
        with open(current, encoding='utf-8') as f:
            loaded = json.load(f)
        mutate(loaded)
        with open(current, 'w', encoding='utf-8') as f:
            json.dump(loaded, f)
        return current

    def test_a_block_replaced_by_a_scalar_is_rejected(self, appdata):
        def _break(s):
            s['profiling'] = 'off'

        current = self._write_current(appdata, _break)
        with open(current, 'rb') as f:
            before = f.read()
        assert self._load(appdata) is not None
        with open(current, 'rb') as f:
            assert f.read() == before

    def test_a_nested_block_replaced_by_a_scalar_is_rejected(self, appdata):
        # The walk has to descend, not just check the top level.
        def _break(s):
            s['profiling']['handle_trace_enabled'] = {'unexpectedly': 'a dict'}
            s['frame'] = 12

        self._write_current(appdata, _break)
        assert self._load(appdata) is not None

    def test_a_missing_key_is_accepted(self, appdata):
        # An install predating a migration legitimately lacks whole blocks;
        # the default merge is what fills them in.
        def _drop(s):
            s.pop('profiling', None)

        self._write_current(appdata, _drop)
        assert self._load(appdata) is None

    def test_an_extra_key_is_accepted(self, appdata):
        # Users and plugins may hold keys the template never heard of.
        def _add(s):
            s['a_plugin_put_this_here'] = {'nested': [1, 2, 3]}

        self._write_current(appdata, _add)
        assert self._load(appdata) is None

    def test_scalar_types_are_never_inspected(self, appdata):
        # int/float are interchangeable across this file and null is a
        # legitimate unset. Rejecting on scalar type would discard configs
        # that work today.
        def _retype(s):
            s['profiling']['metrics_interval_s'] = 60  # template ships null
            s['profiling']['open_files_enabled'] = 1  # template ships false
            for layer in ('BF', LED0):
                if layer in s and isinstance(s[layer], dict):
                    s[layer]['gain_db'] = 3  # template ships a float

        self._write_current(appdata, _retype)
        assert self._load(appdata) is None

    def test_an_unreadable_template_does_not_condemn_a_good_config(self, appdata):
        # A settings.json truncated by a bad upgrade must not be reported as
        # "current.json could not be used", sending the user to delete the
        # one file that was still readable. It is the installation's fault,
        # and the refusal names the template.
        current = appdata / 'data' / 'current.json'
        before = current.read_bytes()
        with open(appdata / 'data' / 'settings.json', 'w', encoding='utf-8') as f:
            f.write('{"truncated": ')

        with pytest.raises(InstallationFileError) as refused:
            self._load(appdata)

        assert refused.value.file_path.name == 'settings.json'
        assert current.read_bytes() == before

    def test_a_missing_template_is_refused_not_skipped(self, appdata):
        # Without the template the merge has nothing to add, and the user's
        # file would run without every key added since it was written.
        os.remove(appdata / 'data' / 'settings.json')

        with pytest.raises(InstallationFileError) as refused:
            self._load(appdata)

        assert refused.value.file_path.name == 'settings.json'

    def test_a_fresh_install_with_an_unreadable_template_is_refused(self, appdata):
        os.remove(appdata / 'data' / 'current.json')
        with open(appdata / 'data' / 'settings.json', 'w', encoding='utf-8') as f:
            f.write('{"truncated": ')

        with pytest.raises(InstallationFileError) as refused:
            self._load(appdata)

        assert refused.value.file_path.name == 'settings.json'


class TestALateRejectionGetsTheSamePolicy:
    """A value that parses and is still unusable arrives AFTER the load.

    prepare_settings rejects what it can see: a file that will not parse,
    containers of the wrong kind, and a stored value outside a range the
    writer holds, replaced for its key alone. A ConfigError bring-up still
    raises for a prepared file (a key the shipped template lacks, an
    installation whose shipped objective is not in its catalogue) reaches
    the host, so the recovery has a second trigger running the same policy;
    the reason strings below are samples of that trigger's message.
    """

    def test_it_answers_the_template_not_the_rejected_values(self, appdata):
        # The host composes its session from what this returns, so the
        # session comes up on the template, never on the rejected file.
        loaded = settings_init.load_lvp_settings(logging.getLogger('t'), str(appdata))
        assert loaded['live_folder'] == '/the-users-own-folder'

        fallen_back = settings_init.fall_back_to_template(
            logging.getLogger('t'), str(appdata), "binning size is not square: '2x4'"
        )

        assert fallen_back['live_folder'] != '/the-users-own-folder', (
            'the fallback answered the rejected configuration'
        )

    @pytest.mark.slow
    def test_it_marks_the_session_provisional(self, appdata, tmp_path):
        # Coming up on the template with saving still enabled is worse than
        # not recovering at all: the 300 s timer writes those defaults over
        # the only copy of the user's configuration.
        settings_init.load_lvp_settings(logging.getLogger('t'), str(appdata))
        fallen_back = settings_init.fall_back_to_template(
            logging.getLogger('t'), str(appdata), "binning size is not square: '2x4'"
        )

        session = _session_on(fallen_back, tmp_path)
        try:
            set_aside = session.bring_up_record.settings_set_aside
        finally:
            session.shutdown()

        assert set_aside is not None
        assert str(set_aside.path) == os.path.join(str(appdata), 'data', 'current.json')
        assert '2x4' in set_aside.message, 'the reason must survive to the user-facing prompt'
        assert not (tmp_path / 'the_sessions.json').exists(), 'the provisional session saved'

    def test_the_users_file_is_not_touched(self, appdata):
        current = appdata / 'data' / 'current.json'
        before = current.read_bytes()

        settings_init.load_lvp_settings(logging.getLogger('t'), str(appdata))
        settings_init.fall_back_to_template(
            logging.getLogger('t'), str(appdata), "binning size is not square: '2x4'"
        )

        assert current.read_bytes() == before, (
            'the recovery rewrote the only copy of the user configuration'
        )

    def test_no_template_is_a_loud_failure(self, appdata):
        settings_init.load_lvp_settings(logging.getLogger('t'), str(appdata))
        os.remove(appdata / 'data' / 'settings.json')

        with pytest.raises(InstallationFileError):
            settings_init.fall_back_to_template(logging.getLogger('t'), str(appdata), 'unusable')


class TestALoadsFactsAreItsSessionsOwn:
    """What a load found is told to the session that load is for, and no other.

    The verdict that the user's file was set aside, and the stored values a
    load replaced, describe one load. A load whose settings no session took
    (a test's, or a window closed before its bring-up) leaves the next
    session in the process saving, asking and telling as its own load says.
    """

    def test_a_fallback_no_session_took_leaves_the_next_session_saving(self, appdata, tmp_path):
        from _lumascope.modules.scope_session import ScopeSession
        from tests.settings_fixtures import complete_settings

        settings_init.fall_back_to_template(
            logging.getLogger('t'), str(appdata), "binning size is not square: '2x4'"
        )
        saved = tmp_path / 'the_next_sessions.json'

        session = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path / 'live')),
            simulate=True,
            settings_file=str(saved),
        )
        try:
            assert session.bring_up_record.settings_set_aside is None
        finally:
            session.shutdown()

        assert saved.exists(), "the session saved nothing: it took another load's verdict"

    def test_a_load_no_session_took_tells_the_next_session_nothing(self, appdata, tmp_path):
        from _lumascope.modules.scope_session import ScopeSession
        from tests.settings_fixtures import complete_settings

        current = appdata / 'data' / 'current.json'
        stored = json.loads(current.read_text(encoding='utf-8'))
        stored['motion']['acceleration_max_pct'] = 500
        current.write_text(json.dumps(stored), encoding='utf-8')
        settings_init.load_lvp_settings(logging.getLogger('t'), str(appdata))
        heard = []

        session = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path / 'live')),
            simulate=True,
            outcome_listener=heard.append,
        )
        session.shutdown()

        assert [n.reason for n in heard if n.reason == 'stored_setting_replaced'] == []
