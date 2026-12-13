# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""New Protocol and Add hand the Session the choices only the panel knows.

The protocol panel builds its protocol through
`ScopeSession.new_shown_protocol`, which builds as `new_protocol`, the call a
script makes, does. Tiling and z-stacking are that member's arguments, not
stored settings, and so is the schedule on screen, which the shown protocol
holds:
neither survives a restart, so nothing but the running widgets can say what
the user chose. A caller that leaves them to the member's defaults gets 1x1
and no z-stack, and the protocol it builds is well-formed, validates clean,
and silently lacks the user's choice. That is the trap this pins: the panel
states both, from its own spinner and toggle, every time.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import _lumascope.modules.app_context as _app_ctx
import ui.protocol_settings as ps
from _lumascope.modules.exceptions import ProtocolRunRefusedError

PERIOD_S = 7 * 60.0
DURATION_S = 3 * 3600.0


def _on_screen() -> SimpleNamespace:
    """The shown protocol, whose schedule New starts from; unchanged since it
    was saved, so New asks nothing first."""
    # a stand-in by design: the subject is what the panel hands the
    # Session's builder, which is the catcher here.
    return SimpleNamespace(period_s=PERIOD_S, duration_s=DURATION_S, has_unsaved_changes=False)


class _Panel(ps.ProtocolSettings):
    """The real class with construction bypassed and the two widgets present.

    Its protocol is the context's session's ``shown_protocol``.
    """

    def __init__(self, tiling: str, use_zstacking: bool):
        self.ids = {
            'tiling_size_spinner': SimpleNamespace(text=tiling),
            'acquire_zstack_id': SimpleNamespace(active=use_zstacking),
        }

    def update_step_ui(self):
        # The redraw runs whatever the outcome; the stand has no stage to draw.
        pass


def _drive_new_protocol(monkeypatch, *, tiling: str, use_zstacking: bool) -> dict:
    """Click New Protocol and return what the panel asked the Session for.

    The builder refuses, so the handler returns right after the ask; the
    choices are stated before any protocol exists, which is the moment
    under test.
    """
    asked: dict = {}

    def new_shown_protocol(**choices):
        asked.update(choices)
        raise ProtocolRunRefusedError(reason='zstack_not_configured', message='m')

    session = SimpleNamespace(new_shown_protocol=new_shown_protocol, shown_protocol=_on_screen())
    monkeypatch.setattr(_app_ctx, 'ctx', SimpleNamespace(session=session))

    _Panel(tiling, use_zstacking).new_protocol()

    assert asked, 'the click never reached the Session'
    return asked


def test_the_panels_tiling_and_zstack_choices_reach_the_session(monkeypatch):
    asked = _drive_new_protocol(monkeypatch, tiling='2x2', use_zstacking=True)
    assert asked == {
        'tiling': '2x2',
        'use_zstacking': True,
        'period_s': PERIOD_S,
        'duration_s': DURATION_S,
    }


def test_the_defaults_are_stated_too_never_left_to_the_member(monkeypatch):
    """1x1 and no z-stack are stated, not inherited: the member's defaults
    exist for callers with no widgets, and the panel is not one of them."""
    asked = _drive_new_protocol(monkeypatch, tiling='1x1', use_zstacking=False)
    assert asked == {
        'tiling': '1x1',
        'use_zstacking': False,
        'period_s': PERIOD_S,
        'duration_s': DURATION_S,
    }


def _drive_add(monkeypatch, *, use_zstacking: bool) -> dict:
    """Click Add and return what the panel asked the Session for."""
    asked: dict = {}

    def add_step(protocol, **choices):
        asked.update(choices)
        raise ProtocolRunRefusedError(reason='zstack_not_configured', message='m')

    monkeypatch.setattr(
        _app_ctx,
        'ctx',
        SimpleNamespace(session=SimpleNamespace(add_step=add_step, shown_protocol=_on_screen())),
    )
    panel = _Panel('1x1', use_zstacking)
    panel.curr_step = 0

    with pytest.raises(ProtocolRunRefusedError):
        panel.insert_step_ex(after_current_step=True)
    return asked


def test_add_states_the_panels_zstack_choice(monkeypatch):
    """Add takes the Enable Z-Stack box as New does: with it left to the
    member's default, a ticked box added flat steps and the run took one
    image per channel."""
    assert _drive_add(monkeypatch, use_zstacking=True)['use_zstacking'] is True
    assert _drive_add(monkeypatch, use_zstacking=False)['use_zstacking'] is False


def test_an_unknown_objective_is_shown_not_raised(monkeypatch, tmp_path, caplog, centre_posts):
    """The config carries the active objective, which is unknown on an
    unassigned slot and during every turret move. The panel shows the
    Session's reason as a refusal -- a warning, not an error dialog or an
    ERROR line, nor an exception out of the button handler."""
    import logging

    from _lumascope.modules.notification_center import Severity
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import home_sim_scope
    from tests.settings_fixtures import complete_settings

    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path),
            microscope='LS850T',
            objective_confirmed=True,
            turret_objectives={1: '10x Oly', 2: None, 3: None, 4: None},
        ),
        simulate=True,
    )
    try:
        home_sim_scope(session.scope)
        session.scope.motion.move_turret(2)
        start = len(centre_posts)
        monkeypatch.setattr(_app_ctx, 'ctx', SimpleNamespace(scope=session.scope, session=session))

        with caplog.at_level(logging.WARNING):
            _Panel('1x1', False).new_protocol()

        shown = [
            (n.title, n.detail) for n in centre_posts[start:] if n.severity == Severity.WARNING
        ]
        assert len(shown) == 1, shown
        assert 'slot 2 has no objective assigned' in shown[0][1], shown
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    finally:
        session.shutdown()


def test_new_protocol_goes_ahead_while_a_finished_run_s_files_drain(monkeypatch):
    """Building a protocol writes nothing the drain holds, and the API does
    not refuse it: the drain is no reason for the GUI to say no."""
    session = SimpleNamespace(
        new_shown_protocol=MagicMock(
            side_effect=ProtocolRunRefusedError(reason='files_writing', message='m')
        ),
        shown_protocol=_on_screen(),
    )
    monkeypatch.setattr(_app_ctx, 'ctx', SimpleNamespace(session=session))

    _Panel('1x1', False).new_protocol()

    assert session.new_shown_protocol.called, 'New Protocol was refused by a drain'
