# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A protocol naming glass this scope cannot reach is refused at the LOAD.

The run refused it; the load accepted it. So a user could open a protocol,
see its steps listed, click through them, and only find out at Run that
the scope was never able to perform it -- and every edit made in between
was made against a protocol that was never admissible.

Refusing at the load is the API's job rather than the panel's, which is
what makes it true for REST and a headless caller too. They get it the
same way they already get the refusal for a plate the installation's
labware catalogue does not have.

The reason a load gives is the reason a run gives, deliberately: one rule,
so a caller branching on `turret_objectives_unassigned` handles both
without knowing which surface it came from.
"""

from __future__ import annotations

import dataclasses

import pytest

from tests.ast_seams import gui_modules, walk_defs

from _lumascope.modules.exceptions import ProtocolRunRefusedError
from tests.test_protocol_execution import (  # noqa: F401 -- pytest fixtures
    _make_multi_step_protocol,
    executors,
    scope,
)


ON_TURRET = '10x Oly'
NOT_ON_TURRET = '20x Oly'


def _turret(scope, monkeypatch, *, has_turret=True, carries=(ON_TURRET,)):
    monkeypatch.setattr(
        scope, 'capabilities', dataclasses.replace(scope.capabilities, has_turret=has_turret)
    )
    monkeypatch.setattr(
        scope.runtime_state, 'turret_config', lambda: dict(enumerate(carries, start=1))
    )


def _write_protocol(tmp_path, *objectives):
    """A real protocol file on disk naming exactly these objectives."""
    protocol = _make_multi_step_protocol(
        [{'objective': o, 'name': f'step_{i}'} for i, o in enumerate(objectives)]
    )
    path = tmp_path / 'probe_protocol.tsv'
    protocol.to_file(file_path=path)
    return path


class TestTheLoadRefusesWhatTheRunWouldRefuse:
    def test_glass_no_slot_carries_is_refused_at_load(self, scope, monkeypatch, tmp_path):
        _turret(scope, monkeypatch, carries=(ON_TURRET,))
        path = _write_protocol(tmp_path, NOT_ON_TURRET)

        with pytest.raises(ProtocolRunRefusedError) as refusal:
            scope.protocols.load_protocol(file_path=path)

        assert refusal.value.reason == 'turret_objectives_unassigned'

    def test_an_admissible_file_still_loads(self, scope, monkeypatch, tmp_path):
        _turret(scope, monkeypatch, carries=(ON_TURRET, NOT_ON_TURRET))
        path = _write_protocol(tmp_path, ON_TURRET, NOT_ON_TURRET)

        protocol = scope.protocols.load_protocol(file_path=path)

        assert protocol.num_steps == 2


class TestTheGuiNoLongerKeepsItsOwnCopy:
    def test_the_panel_has_no_objective_validator(self):
        """The GUI copy exempted single-objective protocols; the rule does not.

        Two answers to one question is how the load came to accept what the
        run refused. Pinned by absence because a re-added copy would pass
        every behavioural test while the divergence came back.
        """
        copies = [
            f'{rel_path}: {qualname}'
            for rel_path, tree in gui_modules()
            for qualname, _fn in walk_defs(tree.body)
            if qualname.rsplit('.', 1)[-1] == '_validate_objectives_in_protocol'
        ]
        assert copies == [], (
            f'the GUI is holding its own version of the admissibility rule again: {copies}'
        )
