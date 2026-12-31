# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The GUI reads the Session's one lock record, and writes no run state of its own.

While an exclusive activity runs (protocol run OR live manual
recording), the whole control surface locks except the record/stop
toggle. The Session answers the lock as one record
(``ScopeSession.controls_lock``, a ``ControlsLock``). The window reads
it at each draw and keeps no copy.
"""

import ast
import re

from tests.ast_seams import REPO_ROOT, gui_files, gui_modules


_RETIRED_READS = re.compile(
    r'session\.(run_lockout|run_lockout_named|controls_locked|motion_enabled|exclusive_activity'
    r'|protocol_files_draining|protocol_files_pending|is_protocol_running|run_in_progress'
    r'|recording_active)\b'
)


def _kept_copies(tree):
    """(line, target) of each attribute assigned from the Session's lock record or live work."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        if not any(
            isinstance(read, ast.Attribute) and read.attr in ('controls_lock', 'live_work')
            for read in ast.walk(node.value)
        ):
            continue
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Attribute):
                yield node.lineno, ast.unparse(target)


class TestTheGuiReadsTheLockRecord:
    """The GUI reads the lock through the record,
    ``session.controls_lock`` or ``session.live_work`` -- and none of the Session's one-fact reads the record replaced,
    which are gone: a read of one under a test's stand-in session would
    pass, and fail only in the running app."""

    def test_the_pattern_finds_a_retired_read(self):
        # The instrument's known positive: a clean sweep below means
        # nothing matched, not that the pattern cannot.
        assert _RETIRED_READS.search('if ctx.session.run_lockout:')
        assert _RETIRED_READS.search('session.protocol_files_pending)')
        assert not _RETIRED_READS.search('session.controls_lock.run_lockout')

    def test_no_gui_file_reads_a_retired_read(self):
        offenders = [
            f'{path.relative_to(REPO_ROOT)}:{number}: {line.strip()}'
            for path in [REPO_ROOT / rel for rel in gui_files()]
            for number, line in enumerate(path.read_text().splitlines(), 1)
            if _RETIRED_READS.search(line)
        ]
        assert not offenders, offenders

    def test_no_window_keeps_a_copy_of_the_record(self):
        # A copy is as fresh as the last edge that wrote it; a draw reads
        # the Session's record.
        offenders = [
            f'{path}:{line} {target}'
            for path, tree in gui_modules()
            for line, target in _kept_copies(tree)
        ]
        assert not offenders, f'read session.controls_lock where it is drawn: {offenders}'

    def test_the_walk_finds_a_kept_copy(self):
        planted = ast.parse('def draw(self):\n    self.lock = self.session.controls_lock\n')
        assert [target for _line, target in _kept_copies(planted)] == ['self.lock']

    def test_no_gui_file_announces_a_run_state_edge(self):
        # Every edge is the Session's own (a claim, a drain, a recording);
        # a republish from the GUI is an edge only the GUI can see.
        offenders = [
            str(path.relative_to(REPO_ROOT))
            for path in [REPO_ROOT / rel for rel in gui_files()]
            if 'notify_run_state' in path.read_text()
        ]
        assert not offenders, offenders


class TestNoCallerSideRunStateCommit:
    """Run-state truth is the session claim, committed inside start()
    and mirrored by the session run-state listener. No UI code may
    write the retired caller-side stores -- each reappearance is a
    second store whose strand / mis-restore family this migration
    retired (the refused-run wedge, the blanket motion re-enable on
    stage-less scopes, the generation-token AF lockout)."""

    FORBIDDEN = (
        'protocol_running.set()',
        'protocol_running.clear()',
        'publish_protocol_running(',
        'run_committed_start(',
        'set_motion_capability(',
    )

    def test_no_ui_file_writes_run_state(self):
        for path in [REPO_ROOT / rel for rel in gui_files()]:
            text = path.read_text()
            for marker in self.FORBIDDEN:
                assert marker not in text, (
                    f'{path.name} contains "{marker}" -- run-state truth '
                    'lives on the session; UI code reads the derivations '
                    'and owns cosmetics only'
                )

    def test_xystage_fact_is_derived_not_written(self):
        # The UI used to push the XY fact onto the session, which made the
        # session's copy only as fresh as the last apply. motion_enabled now
        # reads the driver, so there is no write for the UI to get wrong.
        writers = [
            rel for rel in gui_files() if 'xystage_configured' in (REPO_ROOT / rel).read_text()
        ]
        assert not writers, (
            f'{writers}: the UI must not write an XY capability fact onto the session; '
            'motion_enabled derives it from the drivers'
        )
        session_src = (REPO_ROOT / 'src/_lumascope/modules' / 'scope_session.py').read_text()
        assert 'capabilities.has_xy_stage' in session_src, (
            'motion_enabled must derive the XY fact from the live scope'
        )
