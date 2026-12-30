# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Session owns the objective question, its answer and the plain writers.

The objective sets the pixel size stamped into every capture. Whether it is
unknowable -- never confirmed on this install, or the turret sitting on an
unassigned slot -- is a fact the Session decides and exposes as state, so a
REST caller learns it the same way the GUI does; the answer goes back through
``confirm_objective``. The GUI prompt only renders the question. The four
plain writers (objective, slot assign / clear, turret position) live here so
that the settings store and the scope's runtime state can never be written
apart, and so the resolved-optics record fires for every host.
"""

import ast
import dataclasses
import json
import logging
import shutil
import threading
import time
import typing

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules import settings_init
from _lumascope.modules.exceptions import (
    CatalogNameRefusedError,
    ConfigError,
    ObjectiveUnknownError,
    PositionOutOfRangeError,
)
from _lumascope.modules.axes import AxisState
from _lumascope.modules.objectives_loader import DEFAULT_PROPOSED_OBJECTIVE_ID
from _lumascope.modules.scope_session import ObjectiveQuestion, ScopeSession
from _lumascope.rest.app import build_app
from tests.ast_seams import (
    REPO_ROOT,
    Words,
    iter_package_modules,
    parse_module,
    writers_of_settings_keys,
)
from tests.installation_fixtures import copy_installation_files
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings


TURRET_MODEL = 'LS850T'  # data/scopes.json Models: the only Turret:true family
NON_TURRET_MODEL = 'LS850'  # complete_settings()'s own default, Turret:false


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _session(**overrides):
    """A real sim Session on the settings the case needs."""
    return ScopeSession.create(complete_settings(**overrides), simulate=True)


@pytest.fixture
def sessions():
    """Build sessions and shut every one of them down."""
    built = []

    def make(**overrides):
        session = _session(**overrides)
        built.append(session)
        return session

    yield make
    for session in reversed(built):
        try:
            session.shutdown()
        except Exception:
            logging.getLogger(__name__).debug(
                'teardown noise is not the measurement', exc_info=True
            )


def _turret_settings(**overrides):
    base = {
        'microscope': TURRET_MODEL,
        'objective_confirmed': None,
        'turret_position': 1,
        'turret_objectives': {'1': '4x Oly', '2': None, '3': None, '4': None},
        'objective_id': '20x Oly',
    }
    base.update(overrides)
    return base


def _at_slot(session, slot):
    """Put the turret in a known slot. On a turreted scope the active
    objective is the slot's assignment, and a slot is known only after a
    turret command -- bring-up alone leaves it unknown."""
    home_sim_scope(session.scope)
    session.scope.motion.move_turret(slot)
    return session


def _lines(caplog):
    """Every message the Session and its helpers put on the main log, at the
    level the session's settings set from its bring-up on (INFO here)."""
    return [r.getMessage() for r in caplog.records if r.name == 'LVP']


# ---------------------------------------------------------------------------
# T8 -- objective_question
# ---------------------------------------------------------------------------


class TestT8ObjectiveQuestion:
    def test_fresh_install_on_a_turret_model_asks_for_position_1(self, sessions):
        session = _at_slot(sessions(**_turret_settings()), 1)
        question = session.objective_question
        assert question is not None
        assert question.turret_slot == 1
        assert question.proposed == '4x Oly'
        assert question.choices == tuple(session.scope.objective_helper.get_objectives_list())

    def test_a_non_turret_model_asks_without_a_position(self, sessions):
        session = sessions(**_turret_settings(microscope=NON_TURRET_MODEL, objective_id='10x Oly'))
        question = session.objective_question
        assert question is not None
        assert question.turret_slot is None
        # Owed only before anyone confirmed one, so the stored id is the
        # shipped template's, not glass anyone saw: the default is proposed.
        assert question.proposed == DEFAULT_PROPOSED_OBJECTIVE_ID

    def test_confirmed_and_assigned_asks_nothing(self, sessions):
        session = _at_slot(sessions(**_turret_settings(objective_confirmed=True)), 1)
        assert session.objective_question is None

    def test_confirmed_but_the_current_slot_is_empty_asks_for_that_slot(self, sessions):
        session = sessions(
            **_turret_settings(
                objective_confirmed=True,
                turret_position=2,
                turret_objectives={'1': '4x Oly', '2': None, '3': None, '4': None},
            )
        )
        _at_slot(session, 2)
        question = session.objective_question
        assert question is not None
        assert question.turret_slot == 2

    def test_the_position_is_the_live_slot_not_the_stored_one(self, sessions):
        # The stored turret_position says 3; the turret is in slot 2. The
        # question must name the glass actually in the light path.
        session = sessions(
            **_turret_settings(
                objective_confirmed=True,
                turret_position=3,
                turret_objectives={'1': '4x Oly', '2': None, '3': None, '4': None},
            )
        )
        _at_slot(session, 2)
        question = session.objective_question
        assert question is not None
        assert question.turret_slot == 2

    def test_an_owed_question_with_the_slot_unknown_is_none_and_raises_nothing(self, sessions):
        # Bring-up alone leaves the slot unknown: there is no slot to ask
        # about yet, and the event tells the question once the turret lands.
        session = sessions(**_turret_settings())
        assert session.scope.motion.turret_status.slot is None
        assert session.objective_question is None

    def test_a_turret_move_in_flight_owes_no_question(self, sessions, monkeypatch):
        # The slot is unknown for the whole of every turret move. On a
        # confirmed install with every slot assigned that is not a question:
        # asking would put the popup up while the turret is still turning,
        # on every queued move. The objective is unknown meanwhile, and says so.
        from _lumascope.modules.exceptions import ObjectiveUnknownError

        session = _at_slot(
            sessions(
                **_turret_settings(
                    objective_confirmed=True,
                    turret_objectives={
                        '1': '4x Oly',
                        '2': '10x Oly',
                        '3': '20x Oly',
                        '4': '40x Phase',
                    },
                )
            ),
            1,
        )
        motion = session.scope.motion
        released = threading.Event()
        real_status = motion._read_target_status
        monkeypatch.setattr(
            motion,
            '_read_target_status',
            lambda ax: released.is_set() if ax == 'T' else real_status(ax),
        )
        outcome = {}

        def _move():
            try:
                motion.move_turret(2)
                outcome['returned'] = True
            except Exception as e:
                outcome['raised'] = e

        mover = threading.Thread(target=_move)
        mover.start()
        try:
            deadline = time.monotonic() + 5.0
            while motion.get_axis_state('T') != AxisState.MOVING:
                assert time.monotonic() < deadline, 'the turret move never started'
                time.sleep(0.005)
            assert motion.turret_status.slot is None

            assert session.objective_question is None
            with pytest.raises(ObjectiveUnknownError) as excinfo:
                session.scope.runtime_state.resolve_current_objective()
            assert excinfo.value.reason == 'slot_unknown'
        finally:
            released.set()
            mover.join(timeout=10.0)

        assert outcome == {'returned': True}
        assert session.scope.runtime_state.get_current_objective_id() == '10x Oly'
        assert session.objective_question is None

    def test_no_hardware_withholds_the_owed_question(self, sessions):
        session = _at_slot(sessions(**_turret_settings()), 1)
        assert session.objective_question is not None  # owed
        session.scope._no_hardware = True
        assert session.scope.no_hardware is True  # the lever works
        assert session.objective_question is None

    def test_no_hardware_with_nothing_owed_says_nothing(self, caplog, sessions):
        session = _at_slot(sessions(**_turret_settings(objective_confirmed=True)), 1)
        session.scope._no_hardware = True
        assert session.scope.no_hardware is True  # the lever works
        assert session.objective_question is None
        assert not any('no hardware' in line for line in _lines(caplog)), _lines(caplog)

    def test_provisional_settings_withhold_the_question(self, sessions):
        # Withheld on a known slot, so the slot is not why. Why it is
        # withheld is logged when the event tells it, never at a read:
        # tests/test_the_objective_question_event_tells_every_change.py.
        session = _at_slot(
            sessions(
                **_turret_settings(),
                **{settings_init.SET_ASIDE: ('/data/current.json', 'invalid JSON')},
            ),
            1,
        )
        assert session.objective_question is None

    def test_a_proposal_outside_the_catalogue_falls_back_to_the_default(self, sessions):
        # Slot values are stored as written, so a slot can name something
        # outside the catalogue; the question proposes only the live slot's
        # assignment, and falls back to the catalogue's default.
        session = sessions(
            **_turret_settings(
                turret_position=2,
                turret_objectives={'1': None, '2': 'banana', '3': None, '4': None},
                objective_id='20x Oly',
            )
        )
        _at_slot(session, 2)
        assert session.settings['turret_objectives'][2] == 'banana'
        assert 'banana' not in session.scope.objective_helper.get_objectives_list()
        question = session.objective_question
        assert question is not None
        assert question.turret_slot == 2
        assert question.proposed == DEFAULT_PROPOSED_OBJECTIVE_ID

    def test_a_stored_id_outside_the_catalogue_is_replaced_at_bring_up(self, sessions):
        # '4' is a prefix of '4x Oly'. The catalogue loader used to bind a
        # partial id to its first prefix match, so this state was
        # constructible and the question had to cope with it; the loader now
        # refuses anything but an exact key, and bring-up replaces a stored
        # id that is not one with the shipped objective -- on a scope with no
        # turret, the one kind whose bring-up reads the stored id -- so no
        # session ever holds it.
        session = sessions(**_turret_settings(microscope=NON_TURRET_MODEL, objective_id='4'))
        assert session.settings['objective_id'] == session.scope.settings_template['objective_id']

    def test_a_turreted_bring_up_does_not_read_the_stored_id(self, sessions):
        # The objective is the slot's assignment; a stored id is not consulted.
        session = sessions(**_turret_settings(objective_id='4'))
        assert session.scope.runtime_state.get_current_objective_id() is None
        _at_slot(session, 1)
        assert session.scope.runtime_state.get_current_objective_id() == '4x Oly'

    def test_the_stored_position_is_not_consulted(self, sessions):
        # A hand-edited, unparseable stored position no longer matters: the
        # slot is the one motion reports.
        session = _at_slot(sessions(**_turret_settings(turret_position='three')), 1)
        question = session.objective_question
        assert question is not None
        assert question.turret_slot == 1

    def test_the_proposal_never_comes_from_the_stored_id(self, sessions):
        # On a turret model the stored objective_id is a turretless
        # selection left in the file; an unassigned slot proposes the
        # catalogue's default, not that leftover.
        session = sessions(
            **_turret_settings(
                turret_objectives={'1': None, '2': None, '3': None, '4': None},
                objective_id='20x Oly',
            )
        )
        _at_slot(session, 1)
        question = session.objective_question
        assert question is not None
        assert question.proposed == DEFAULT_PROPOSED_OBJECTIVE_ID
        assert question.proposed != '20x Oly'

    def test_a_returned_question_logs_nothing(self, caplog, sessions):
        # The renderer logs its own show; a polled read must not log per poll.
        session = _at_slot(sessions(**_turret_settings()), 1)
        caplog.clear()
        assert session.objective_question is not None
        assert not any('objective question' in line for line in _lines(caplog)), _lines(caplog)


# ---------------------------------------------------------------------------
# T9 -- confirm_objective()
# ---------------------------------------------------------------------------


class TestT9ConfirmObjective:
    def test_a_confirm_writes_the_slot_and_the_flag(self, sessions):
        session = _at_slot(sessions(**_turret_settings(turret_position=2)), 2)
        assert session.confirm_objective('10x Oly', slot=2) is True
        # The active objective is derived from the slot; no stored copy moves.
        assert session.scope.runtime_state.get_current_objective_id() == '10x Oly'
        assert session.settings['objective_id'] == '20x Oly'
        assert session.settings['turret_objectives'][2] == '10x Oly'
        assert session.settings['objective_confirmed'] == 'turret'

    def test_confirming_the_held_objective_reports_no_change(self, sessions):
        session = _at_slot(sessions(**_turret_settings(turret_position=2)), 2)
        assert session.confirm_objective('10x Oly', slot=2) is True
        assert session.confirm_objective('10x Oly', slot=2) is False
        assert session.settings['objective_confirmed'] == 'turret'

    def test_a_confirm_binds_the_slot_it_names(self, sessions):
        session = _at_slot(sessions(**_turret_settings(turret_position=2)), 2)
        session.confirm_objective('4x Oly', slot=2)
        assert session.scope.runtime_state.get_current_objective_id() == '4x Oly'
        assert session.settings['turret_objectives'][2] == '4x Oly'
        assert session.settings['objective_confirmed'] == 'turret'

    @pytest.mark.parametrize('bad', ['banana', '4', ''])
    def test_a_non_catalogue_id_raises_before_any_write(self, sessions, bad):
        session = sessions(**_turret_settings(turret_position=2))
        before = (
            session.settings['objective_id'],
            session.scope.runtime_state.get_current_objective_id(),
            dict(session.settings['turret_objectives']),
            session.settings.get('objective_confirmed'),
        )
        with pytest.raises(ConfigError):
            session.confirm_objective(bad, slot=2)
        after = (
            session.settings['objective_id'],
            session.scope.runtime_state.get_current_objective_id(),
            dict(session.settings['turret_objectives']),
            session.settings.get('objective_confirmed'),
        )
        assert before == after

    def test_a_confirm_without_a_position_writes_no_slot(self, sessions):
        session = sessions(**_turret_settings(microscope=NON_TURRET_MODEL))
        before = dict(session.settings['turret_objectives'])
        session.confirm_objective('4x Oly')
        assert dict(session.settings['turret_objectives']) == before
        # Without a turret the confirmation names the objective confirmed.
        assert session.settings['objective_confirmed'] == '4x Oly'

    def test_after_a_confirm_the_question_is_answered(self, sessions):
        session = _at_slot(sessions(**_turret_settings(turret_position=2)), 2)
        session.confirm_objective('4x Oly', slot=2)
        assert session.objective_question is None


# ---------------------------------------------------------------------------
# T10 -- the plain writers
# ---------------------------------------------------------------------------


class TestT10SelectObjective:
    def test_selecting_the_held_id_is_a_no_op(self, caplog, sessions):
        session = _at_slot(sessions(**_turret_settings()), 1)
        held = session.scope.runtime_state.get_current_objective_id()
        assert held == '4x Oly'  # slot 1's assignment, derived
        caplog.clear()
        assert session.select_objective(held) == held
        assert not any('[Optics' in line for line in _lines(caplog)), _lines(caplog)

    def test_a_new_id_turns_to_its_slot_and_records_the_optics(self, caplog, sessions):
        session = _at_slot(
            sessions(
                **_turret_settings(
                    turret_objectives={'1': '4x Oly', '2': '10x Oly', '3': None, '4': None}
                )
            ),
            1,
        )
        # Slot 1's objective read (and so recorded) before the act.
        assert session.scope.runtime_state.get_current_objective_id() == '4x Oly'
        caplog.clear()
        assert session.select_objective('10x Oly') == '10x Oly'
        assert session.scope.motion.turret_status.slot == 2
        assert session.settings['turret_objectives'][1] == '4x Oly'
        assert session.scope.runtime_state.get_current_objective_id() == '10x Oly'
        optics = [line for line in _lines(caplog) if line.startswith('[Optics')]
        assert len(optics) == 1, _lines(caplog)
        assert 'objective=10x Oly' in optics[0]
        assert 'um/px' in optics[0] and 'no image scale' not in optics[0], optics[0]

    @pytest.mark.parametrize('bad', ['4', '', 'banana'])
    def test_a_non_catalogue_id_is_refused_before_any_write(self, sessions, bad):
        # '4' is a prefix of a catalogue key and '' a prefix of every key:
        # the two shapes the loader once bound to a first match instead of
        # refusing. The refusal is the loader's, and it lands before the
        # member writes anything.
        session = sessions(**_turret_settings())
        before = (
            session.settings['objective_id'],
            session.scope.runtime_state.get_current_objective_id(),
        )
        with pytest.raises(ConfigError):
            session.select_objective(bad)
        assert (
            session.settings['objective_id'],
            session.scope.runtime_state.get_current_objective_id(),
        ) == before

    def test_the_held_id_is_always_a_key(self, sessions):
        # A stored id that is not an exact key is replaced at bring-up and
        # then answers unknown, nobody having confirmed the replacement
        # (tests/test_an_unconfirmed_turretless_objective_is_unknown.py), so
        # the "no change" branch can only ever compare a key against a key.
        session = _at_slot(sessions(**_turret_settings()), 1)
        held = session.scope.runtime_state.get_current_objective_id()
        assert held in session.scope.objective_helper.get_objectives_list()
        assert session.select_objective(held) == held

    def test_a_pick_before_the_turret_is_homed_is_refused_by_the_move(self, sessions):
        # Bring-up alone leaves the turret unhomed: the move refuses, and no
        # slot is written.
        from _lumascope.modules.exceptions import AxisStateUnknownError

        session = sessions(
            **_turret_settings(
                turret_objectives={'1': '4x Oly', '2': '10x Oly', '3': None, '4': None}
            )
        )
        before = dict(session.settings['turret_objectives'])
        with pytest.raises(AxisStateUnknownError) as refused:
            session.select_objective('10x Oly')
        assert refused.value.reason == 'position_unknown'
        assert session.settings['turret_objectives'] == before


class TestT10TurretWriters:
    def test_assign_writes_the_int_key_and_the_runtime_config(self, sessions):
        session = sessions(**_turret_settings())
        session.assign_turret_objective(2, '10x Oly')
        assert session.settings['turret_objectives'][2] == '10x Oly'
        assert session.scope.runtime_state.turret_config()[2] == '10x Oly'

    @pytest.mark.parametrize('position', [5])
    def test_a_bad_position_is_refused_as_out_of_range(self, sessions, position):
        session = sessions(**_turret_settings())
        before = dict(session.settings['turret_objectives'])
        with pytest.raises(PositionOutOfRangeError) as refused:
            session.assign_turret_objective(position, '10x Oly')
        assert refused.value.reason == 'position_out_of_range'
        assert refused.value.bound == 'turret slots'
        assert session.settings['turret_objectives'] == before

    def test_a_bad_id_raises_and_leaves_the_slot(self, sessions):
        session = sessions(**_turret_settings())
        before = dict(session.settings['turret_objectives'])
        with pytest.raises(CatalogNameRefusedError) as refused:
            session.assign_turret_objective(2, 'banana')
        assert refused.value.reason == 'objective_not_in_catalog'
        assert dict(session.settings['turret_objectives']) == before

    @pytest.mark.parametrize(
        ('slot', 'objective_id'),
        [(2, '10x Oly'), (1, '4x Oly')],
        ids=['binds_another_slot', 'rebinds_the_light_paths_own'],
    )
    def test_a_wire_assignment_leaves_no_question_owed(self, sessions, slot, objective_id):
        """``PUT turret_objective`` is a person saying which glass a slot
        holds, so it records the confirmation as ``confirm_objective`` does:
        whichever slot it binds, and when it re-binds the slot in the light
        path to the assignment the question proposes."""
        session = _at_slot(sessions(**_turret_settings()), 1)
        assert session.objective_question is not None
        with TestClient(build_app(session)) as client:
            answer = client.put(
                '/api/v1/turret_objective', json={'slot': slot, 'objective_id': objective_id}
            )
        assert answer.status_code == 200, answer.text
        assert session.objective_question is None

    def test_clear_empties_the_slot(self, sessions):
        session = sessions(**_turret_settings())
        session.clear_turret_objective(1)
        assert session.settings['turret_objectives'][1] is None
        assert session.scope.runtime_state.turret_config()[1] is None


class TestT10TurretPosition:
    """No turret position is stored: each protocol step records its own slot.

    A saved position was once preferred between slots carrying one
    objective. One preference for every step sent every step naming that
    objective to one slot, and the startup move to slot 1 overwrote it on
    every launch."""

    def test_a_stored_position_is_dropped_and_a_save_writes_none(self, tmp_path):
        saved = tmp_path / 'current.json'
        session = ScopeSession.create(
            complete_settings(**_turret_settings(turret_position=3)),
            simulate=True,
            settings_file=str(saved),
        )
        assert 'turret_position' not in session.settings
        session.shutdown()
        assert 'turret_position' not in json.loads(saved.read_text())


# ---------------------------------------------------------------------------
# T14 -- the resolved-optics record is the Session's, single-homed
# ---------------------------------------------------------------------------


class TestT14OpticsRecord:
    def test_the_bring_up_record_carries_a_real_scale(self, caplog):
        session = ScopeSession.create(
            complete_settings(
                **_turret_settings(microscope=NON_TURRET_MODEL, objective_confirmed='20x Oly')
            ),
            simulate=True,
        )
        try:
            optics = [line for line in _lines(caplog) if line.startswith('[Optics')]
            assert len(optics) == 1, _lines(caplog)
            assert 'um/px' in optics[0] and 'no image scale' not in optics[0], optics[0]
            assert f'binning={session.scope.camera.read_binning()}' in optics[0]
        finally:
            session.shutdown()

    def test_an_objective_change_records_the_optics_without_asking_the_camera(self, caplog):
        # The record made a fresh camera read inside a swallow on each
        # objective change; it reads the binning the camera last reported.
        from _lumascope.drivers.exceptions import CameraReadFailedError

        session = ScopeSession.create(
            complete_settings(**_turret_settings(microscope=NON_TURRET_MODEL)), simulate=True
        )
        try:
            held = session.scope.camera.binning
            session.scope.simulation.refuse_camera_read('binning', 'failed')

            session.select_objective('10x Oly')
            assert session.scope.runtime_state.get_current_objective_id() == '10x Oly'

            optics = [
                line for line in _lines(caplog) if line.startswith('[Optics') and '10x' in line
            ]
            assert len(optics) == 1, _lines(caplog)
            assert f'binning={held}' in optics[0], optics[0]
            with pytest.raises(CameraReadFailedError):
                session.scope.camera.read_binning()  # the fault is still the camera's next read
        finally:
            session.shutdown()

    def test_the_gui_no_longer_records_the_optics(self):
        # The record fires from the Session's writers, so a GUI call site
        # would be a second home for the same fact.
        modules = list(iter_package_modules(('ui',)))
        modules.append(('lumaviewpro.py', parse_module('lumaviewpro.py')))
        offenders = [
            f'{rel_path}:{node.lineno}'
            for rel_path, tree in modules
            for node in ast.walk(tree)
            if isinstance(node, (ast.Name, ast.Attribute))
            and (getattr(node, 'id', None) or getattr(node, 'attr', None)) == 'log_resolved_optics'
        ]
        assert offenders == [], offenders


class TestPopulatedSlotsSurviveTheLoad:
    """A behaviour-preservation guard for the settings pipeline's ordering.

    ``prepare_settings`` merges the shipped template into the user's file
    BEFORE it normalizes the slot keys to ints. Normalizing first would
    let the merge add the template's string-keyed empty slots beside the
    user's int keys, and the later normalization would let the empties
    win -- every assignment wiped on load. The template's slots must
    DIFFER from the user's for the case to be able to fail, so the
    shipped template is the second input, never a copy of the first.
    """

    def test_a_populated_current_json_keeps_every_assignment(self, tmp_path):
        data = tmp_path / 'data'
        data.mkdir()
        shutil.copy(REPO_ROOT / 'data' / 'settings.json', data / 'settings.json')
        template, _duplicates = settings_init.read_settings_json(str(data / 'settings.json'))
        assert all(value is None for value in template['turret_objectives'].values())
        user = dict(template)
        user['turret_objectives'] = {'1': '4x Oly', '2': '10x Oly', '3': None, '4': '20x Oly'}
        (data / 'current.json').write_text(json.dumps(user))

        settings = settings_init.prepare_settings(
            logging.getLogger('test'), str(tmp_path), fall_back_to_template=False
        )
        rejected = settings_init.take_set_aside(settings)

        assert rejected is None
        assert settings['turret_objectives'] == {1: '4x Oly', 2: '10x Oly', 3: None, 4: '20x Oly'}


# ---------------------------------------------------------------------------
# The exit criterion: the Session members are the ONLY writers of the four facts
# ---------------------------------------------------------------------------

_OBJECTIVE_FACTS = Words(
    {'objective_id', 'turret_objectives', 'turret_position', 'objective_confirmed'}
)

# Each writer is the one home of its fact for every host; a write anywhere
# else is a second store the API cannot see.
_ALLOWED_WRITERS = {
    # A pick without a turret, for ``select_objective`` and
    # ``start_select_objective`` alike.
    ('src/_lumascope/modules/scope_session.py', 'ScopeSession._store_selected_objective'),
    ('src/_lumascope/modules/scope_session.py', 'ScopeSession.assign_turret_objective'),
    ('src/_lumascope/modules/scope_session.py', 'ScopeSession.clear_turret_objective'),
    # Bring-up's replacement of a stored id the catalogue lacks, before the
    # scope is initialized: there is no runtime state yet to write beside
    # the store, and initialize reads the stored id.
    (
        'src/_lumascope/modules/scope_session.py',
        'ScopeSession._replace_an_unknown_stored_objective',
    ),
    # A confirmation stored before it recorded its light path, dated at
    # bring-up, the one place the light path is known.
    (
        'src/_lumascope/modules/scope_session.py',
        'ScopeSession._date_an_undated_objective_confirmation',
    ),
    # A stored unconfirmed flag from before the light path was recorded,
    # folded to the unconfirmed value at load.
    ('src/_lumascope/modules/settings_init.py', 'normalize_loaded_settings'),
    ('src/_lumascope/modules/settings_init.py', '_normalize_turret_slot_keys'),
}


def _writers_of_the_objective_facts():
    # The slot writers are ``settings['turret_objectives'][n] = ...``, the
    # fact's key one level in; the shared census matches that shape.
    return writers_of_settings_keys(_OBJECTIVE_FACTS)


class TestTheSessionIsTheOnlyWriter:
    def test_no_other_site_writes_an_objective_fact(self):
        writers = _writers_of_the_objective_facts()
        assert writers - _ALLOWED_WRITERS == set(), sorted(writers - _ALLOWED_WRITERS)

    def test_the_allowed_writers_still_write(self):
        # A pin over an empty set proves nothing: every named writer must
        # still be found writing, or the walk is broken.
        writers = _writers_of_the_objective_facts()
        assert _ALLOWED_WRITERS - writers == set(), sorted(_ALLOWED_WRITERS - writers)


# ---------------------------------------------------------------------------
# The question asked on purpose, for the slot in the light path
# ---------------------------------------------------------------------------


class TestTheAskedQuestion:
    """``current_slot_objective_question``: the owed question's proposal
    rule, for the slot in the light path, at any time."""

    SLOTS: typing.ClassVar = {'1': '10x Oly', '2': '4x Oly', '3': None, '4': 'no such glass'}

    def _turreted(self, sessions):
        return sessions(**_turret_settings(objective_confirmed=True, turret_objectives=self.SLOTS))

    def test_it_proposes_the_slot_s_assignment(self, sessions):
        question = _at_slot(self._turreted(sessions), 2).current_slot_objective_question
        assert (question.turret_slot, question.proposed) == (2, '4x Oly')

    def test_a_slot_holding_glass_the_catalogue_lacks_proposes_the_default(self, sessions):
        session = _at_slot(self._turreted(sessions), 4)
        question = session.current_slot_objective_question
        assert question.proposed == DEFAULT_PROPOSED_OBJECTIVE_ID
        session.confirm_objective(question.proposed, slot=question.turret_slot)
        assert session.settings['turret_objectives'][4] == DEFAULT_PROPOSED_OBJECTIVE_ID

    def test_an_unknown_slot_is_refused(self, sessions):
        with pytest.raises(ObjectiveUnknownError) as excinfo:
            _ = self._turreted(sessions).current_slot_objective_question
        assert excinfo.value.reason == 'slot_unknown'

    def test_a_scope_with_no_turret_is_asked_with_no_slot(self, sessions):
        """Without a turret the question names no slot, and its answer goes
        back through ``confirm_objective`` with none."""
        turretless = sessions(
            microscope=NON_TURRET_MODEL, objective_confirmed=True, objective_id='4x Oly'
        )
        question = turretless.current_slot_objective_question
        turretless.confirm_objective('20x Phase', slot=question.turret_slot)
        assert (question.turret_slot, question.proposed) == (None, '4x Oly')
        assert turretless.scope.runtime_state.get_current_objective_id() == '20x Phase'

    def test_clearing_the_slot_in_the_light_path_while_it_is_unknown_is_refused(self, sessions):
        session = self._turreted(sessions)
        with pytest.raises(ObjectiveUnknownError) as excinfo:
            session.clear_current_turret_objective()
        assert excinfo.value.reason == 'slot_unknown'
        assert session.settings['turret_objectives'] == {int(k): v for k, v in self.SLOTS.items()}


class TestTheQuestionAndItsAnswer:
    def test_the_template_ships_the_objective_unconfirmed(self):
        # A shipped confirmation (or a missing flag read as one) would
        # silently skip the one question that makes a person confirm the
        # shipped 20x default.
        # pin-justified: the shipped default in data/settings.json is the
        # contract a fresh install receives.
        template = json.loads((REPO_ROOT / 'data' / 'settings.json').read_text())
        assert template['objective_confirmed'] is None

    def test_the_question_carries_no_per_trigger_variant(self):
        """The question every client is told is one shape, a slot, a proposal
        and the choices, so its words cannot vary by what raised it."""
        assert [f.name for f in dataclasses.fields(ObjectiveQuestion)] == [
            'turret_slot',
            'proposed',
            'choices',
        ]

    def test_an_answer_reaches_disk(self, tmp_path):
        data = tmp_path / 'data'
        data.mkdir()
        shutil.copy(REPO_ROOT / 'data' / 'settings.json', data / 'current.json')
        copy_installation_files(data)
        shutil.copy(REPO_ROOT / 'data' / 'settings.json', data / 'settings.json')
        session = ScopeSession.create(
            ScopeSession.load_user_settings(str(tmp_path)),
            installation_path=str(tmp_path),
            simulate=True,
            settings_file=str(data / 'current.json'),
        )

        # The shipped template's model has no turret: no slot.
        session.confirm_objective(session.settings['objective_id'])
        session.shutdown()

        saved = json.loads((data / 'current.json').read_text(encoding='utf-8'))
        assert saved['objective_confirmed'] == session.settings['objective_id']
