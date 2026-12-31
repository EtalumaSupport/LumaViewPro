# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The unreadable current.json: the remedy at the API, and what the log says of it.

A session brought up on the shipped template because its current.json could
not be read holds provisional settings: its writes stay in memory, said once
(``SettingsNotSavedNotice``, pinned in
``tests/test_every_accepted_settings_write_is_saved.py``), until the file is
set aside through the session. A set-aside that fails is raised there and
leaves the settings provisional.

Around it, the facts the log must keep: a popup or notification record stays
one physical line, and the debug banner never names a settings file it could
not read.
"""

import pathlib
import json
import logging
import shutil

import pytest

import _lumascope.modules.notification_center as notification_center
import _lumascope.modules.settings_init as settings_init
from _lumascope.modules import gui_logger
from _lumascope.modules.exceptions import SettingsFileNotReplacedError
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.scope_session import ScopeSession
from tests.ast_seams import REPO_ROOT
from tests.installation_fixtures import copy_installation_files

SHIPPED_TEMPLATE = REPO_ROOT / 'data' / 'settings.json'

CATALOGUE = ['4x Oly', '10x Oly', '20x Oly', '40x Oly']

# The dialog whose own message is the worst offender in the multiline
# cluster: seven physical lines, written into a line-oriented record.
SEVEN_LINE_MESSAGE = (
    'C:/Users/op/Documents/LumaViewPro/data/current.json\n\n'
    'not valid JSON (Expecting value: line 1 column 1)\n\n'
    'LumaViewPro is running on default settings. Your file has not been '
    'changed, and nothing will be saved until you choose.\n\n'
    'Start over with defaults, and keep the old file alongside it for '
    'support? Or quit now so the file can be repaired?'
)


# ---------------------------------------------------------------------------
# Runtime stands
# ---------------------------------------------------------------------------


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def captured_logs():
    """Attach a handler directly to named loggers and hand back the records.

    Not caplog: these loggers are configured with propagate=False in a
    real run, so a root-level capture would see nothing there even
    though it happens to work under the harness.
    """
    attached = []

    def _capture(name):
        log = logging.getLogger(name)
        handler = _CaptureHandler()
        attached.append((log, handler, log.level))
        log.addHandler(handler)
        log.setLevel(logging.DEBUG)
        return handler.records

    yield _capture

    for log, handler, level in attached:
        log.removeHandler(handler)
        log.setLevel(level)


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A headless session over a private data directory."""
    data = tmp_path / 'data'
    data.mkdir()
    shutil.copy(SHIPPED_TEMPLATE, data / 'settings.json')
    shutil.copy(SHIPPED_TEMPLATE, data / 'current.json')
    # The factory builds the session's helpers from this root and refuses
    # to configure the scope without them.
    copy_installation_files(data)
    return ScopeSession.create(
        ScopeSession.load_user_settings(str(tmp_path)),
        installation_path=str(tmp_path),
        simulate=True,
    )


def _set_aside(tmp_path) -> tuple[str, str]:
    """The current.json the GUI set aside, as its load records it."""
    return (str(tmp_path / 'data' / 'current.json'), 'not valid JSON')


@pytest.fixture
def provisional_session(tmp_path):
    """A headless session brought up on its data directory's template, its current.json set aside."""
    data = tmp_path / 'data'
    data.mkdir()
    shutil.copy(SHIPPED_TEMPLATE, data / 'settings.json')
    shutil.copy(SHIPPED_TEMPLATE, data / 'current.json')
    copy_installation_files(data)
    settings = ScopeSession.load_user_settings(str(tmp_path))
    settings[settings_init.SET_ASIDE] = _set_aside(tmp_path)
    built = ScopeSession.create(settings, installation_path=str(tmp_path), simulate=True)
    yield built
    built.shutdown()


# ---------------------------------------------------------------------------
# E1 -- the question is posed where an answer can be given
# ---------------------------------------------------------------------------


class TestTheQuestionIsAskable:
    @pytest.mark.slow
    def test_a_failed_retire_raises_its_own_fault_and_keeps_the_settings_provisional(
        self, monkeypatch, provisional_session
    ):
        """The retire is the API an L2 caller reaches too, so the failure
        is raised there, typed and chained from the OS's error, and the
        state it would have changed is left as it was."""
        locked = PermissionError(13, 'Permission denied', 'current.json')

        def _locked(src, dst):
            raise locked

        monkeypatch.setattr(settings_init.os, 'replace', _locked)

        with pytest.raises(SettingsFileNotReplacedError) as raised:
            provisional_session.retire_set_aside_settings()

        assert raised.value.__cause__ is locked
        assert 'Permission denied' in str(raised.value)
        assert provisional_session.bring_up_record.settings_set_aside is not None


# ---------------------------------------------------------------------------
# E2 -- failure parity at the API boundary
# ---------------------------------------------------------------------------


class TestTheProvisionalStateIsTheSessions:
    @pytest.mark.slow
    def test_session_exposes_the_provisional_query_and_remedy(
        self, provisional_session, monkeypatch, tmp_path
    ):
        """The GUI must not reach around the Session into settings_init:
        an L2 caller needs the same query and the same remedy."""
        session = provisional_session
        assert session.bring_up_record.settings_set_aside is not None

        calls = []

        # a stand-in by design: the subject is the session's remedy, not the rename.
        def _retire(path):
            calls.append(path)
            return pathlib.Path('/data/current.json.rejected-20260831-120000')

        monkeypatch.setattr(settings_init, 'retire_rejected_current_json', _retire)

        assert session.retire_set_aside_settings() == pathlib.Path(
            '/data/current.json.rejected-20260831-120000'
        )
        assert calls == [_set_aside(tmp_path)[0]]
        assert session.bring_up_record.settings_set_aside is None


# ---------------------------------------------------------------------------
# E4a -- one popup, one log line
# ---------------------------------------------------------------------------


class TestOnePopupOneLine:
    def test_a_multiline_message_logs_as_one_line(self, captured_logs):
        """A continuation line carries no level or timestamp prefix, so
        every line-oriented consumer of the log miscounts -- including
        the post-mortem this defect's own evidence came from. Fixed at
        the record, never per caller.

        Each count is of this test's own record, found by its words: the
        loggers are process-wide, and a record another thread writes
        while the test runs is not one of these."""
        gui = captured_logs('LVP.gui_interactions')
        notify = captured_logs('LVP.notifications')

        def own(records, words):
            return [record for record in records if words in record.getMessage()]

        gui_logger.notification('WARNING', 'Settings file could not be read', SEVEN_LINE_MESSAGE)
        written = own(gui, 'Settings file could not be read')
        assert len(written) == 1
        assert '\n' not in written[0].getMessage()
        assert '\\n' in written[0].getMessage(), 'the breaks must be escaped, not deleted'

        gui.clear()
        notification_center.notifications.notify(
            Severity.WARNING,
            'Settings',
            'Settings file could not be read (one line pin)',
            SEVEN_LINE_MESSAGE,
        )
        posted = own(notify, 'Settings file could not be read (one line pin)')
        assert len(posted) == 1
        assert '\n' not in posted[0].getMessage()
        # The bus writes the forensic record too; both surfaces stay flat.
        forensic = own(gui, 'Settings file could not be read (one line pin)')
        assert len(forensic) == 1
        assert '\n' not in forensic[0].getMessage()

        gui.clear()
        gui_logger.popup_response('Objective\nconfirm', 'Use\ndefaults')
        answered = own(gui, 'Objective')
        assert len(answered) == 1
        assert '\n' not in answered[0].getMessage()

    def test_one_line_is_reversible(self):
        """Escaping rather than indenting: an indented continuation is
        still multiple physical lines, and the original text has to be
        recoverable from the record."""
        assert gui_logger.one_line('a\nb\r\nc\rd') == 'a\\nb\\nc\\nd'


# ---------------------------------------------------------------------------
# E4b -- the banner tells the truth
# ---------------------------------------------------------------------------


class TestTheDebugBannerTellsTheTruth:
    def test_a_rejected_current_json_is_not_named_as_the_debug_source(self, tmp_path, monkeypatch):
        """The startup banner reported "(from current.json)" for a file
        the reader had just refused -- the one line that would have told
        the bench operator the truth 19 s into the log. The shipped file
        answers instead, as preparation's fallback does, and is named."""
        data = tmp_path / 'data'
        data.mkdir()
        (data / 'current.json').write_text('{"debug_mode": true,,,')
        (data / 'settings.json').write_text(json.dumps({'debug_mode': False}))
        monkeypatch.setattr(settings_init, 'debug_setting_source', None)

        assert settings_init.load_debug_setting(str(tmp_path)) is False
        assert settings_init.debug_setting_source == 'settings.json'

    def test_a_readable_file_is_still_named(self, tmp_path, monkeypatch):
        """Control: the banner must still name the file it did read, or
        the fix has simply blinded it."""
        data = tmp_path / 'data'
        data.mkdir()
        (data / 'current.json').write_text(json.dumps({'debug_mode': True}))
        monkeypatch.setattr(settings_init, 'debug_setting_source', None)

        assert settings_init.load_debug_setting(str(tmp_path)) is True
        assert settings_init.debug_setting_source == 'current.json'

    def test_a_stored_debug_mode_that_is_not_true_or_false_starts_no_debug_logging(
        self, tmp_path, monkeypatch
    ):
        """A hand edit's ``"false"`` is a non-empty string, and was read as
        on; preparation replaces it with the shipped value and tells it, so
        the logger takes the shipped value too, and names that file."""
        data = tmp_path / 'data'
        data.mkdir()
        (data / 'current.json').write_text(json.dumps({'debug_mode': 'false'}))
        (data / 'settings.json').write_text(json.dumps({'debug_mode': False}))
        monkeypatch.setattr(settings_init, 'debug_setting_source', None)

        assert settings_init.load_debug_setting(str(tmp_path)) is False
        assert settings_init.debug_setting_source == 'settings.json'
