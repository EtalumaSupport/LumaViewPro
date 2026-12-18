# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Session owns the active labware, for every host.

Bring-up sets the plate from settings and offers no way back, so before this
surface existed a caller that was not the GUI could start with a plate and
never switch one -- the plate was reachable only through a Kivy spinner
handler. These cases run headless, which is the point: they are the proof that
the capability is not GUI-bound.

The plate decides every well position the program computes, so the settings
store and the scope's runtime state have to move together or not at all. A
name the loader cannot resolve is refused before either store is written: a
write that half-lands leaves the two describing different plates, and the
wrongness is silent -- a capture still happens, at the wrong place.
"""

import logging

import pytest

from _lumascope.modules import labware_loader
from _lumascope.modules.exceptions import ArgumentTypeRefusedError, CatalogNameRefusedError
from _lumascope.modules.scope_session import ScopeSession
from tests.ast_seams import Words, writers_of_settings_keys
from tests.settings_fixtures import complete_settings


STARTING_PLATE = '96 well microplate'
OTHER_PLATE = '384 well microplate'
# data/labware.json's alias map: this plate was renamed, and protocols saved
# under the old name still have to load.
RENAMED_PLATE_OLD_NAME = '384 well Corning Spheroid Microplate'


@pytest.fixture
def sessions():
    """Build sessions and shut every one of them down."""
    built = []

    def make(labware=STARTING_PLATE, **overrides):
        # The starting plate is named here rather than laid over the template,
        # because it belongs inside the protocol block and an override would
        # put it at the top level where nothing reads it.
        settings = complete_settings(**overrides)
        settings.setdefault('protocol', {})['labware'] = labware
        session = ScopeSession.create(settings, simulate=True)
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


def _runtime_plate(session):
    """Which plate the scope is actually on, by its catalogue name."""
    return session.scope.runtime_state.get_labware().id


def _expected_plate(plate_name):
    return labware_loader.WellPlateLoader(installation_path='.').get_plate(labware_id=plate_name).id


class TestSelectingAPlate:
    def test_a_new_plate_moves_both_stores(self, sessions):
        session = sessions()

        assert session.select_labware(OTHER_PLATE) == OTHER_PLATE

        assert session.settings['protocol']['labware'] == OTHER_PLATE
        assert _runtime_plate(session) == _expected_plate(OTHER_PLATE)

    def test_selecting_the_held_plate_is_a_no_op(self, sessions):
        session = sessions()

        assert session.select_labware(STARTING_PLATE) == STARTING_PLATE

        assert session.settings['protocol']['labware'] == STARTING_PLATE

    def test_a_renamed_plate_is_accepted_under_its_old_name_and_stored_under_its_key(
        self, sessions
    ):
        """A protocol saved before the rename still names a real plate.

        The old spelling is accepted and translated here, once: the settings
        store carries the catalogue key, so nothing downstream ever compares
        an old spelling to a key, and a spinner restored from settings finds
        the name in its list.
        """
        session = sessions()

        # Answered in the catalogue's spelling, as the read gives it.
        assert session.select_labware(RENAMED_PLATE_OLD_NAME) == OTHER_PLATE

        assert session.settings['protocol']['labware'] == OTHER_PLATE
        assert _runtime_plate(session) == _expected_plate(OTHER_PLATE)

    def test_the_old_name_of_the_held_plate_is_a_no_op(self, sessions):
        # The held plate is decided on the key, not the spelling handed in.
        session = sessions(labware=OTHER_PLATE)

        assert session.select_labware(RENAMED_PLATE_OLD_NAME) == OTHER_PLATE

        assert session.settings['protocol']['labware'] == OTHER_PLATE


class TestRefusals:
    def test_an_unknown_plate_is_refused_and_moves_nothing(self, sessions):
        session = sessions()
        before = _runtime_plate(session)

        with pytest.raises(CatalogNameRefusedError, match='labware catalog'):
            session.select_labware('Acme 1536 Ultra Plate')

        assert session.settings['protocol']['labware'] == STARTING_PLATE
        assert _runtime_plate(session) == before

    def test_a_non_string_is_refused_at_the_door_and_nothing_stored(self, sessions):
        """A wire payload decodes to whatever it decodes to.

        The loader resolves through a dict lookup, so an unhashable value
        raised a bare TypeError out of the membership test. The argument
        door refuses it first, typed, before the selection is touched.
        """
        session = sessions()

        with pytest.raises(ArgumentTypeRefusedError) as refused:
            session.select_labware(['96 well microplate'])
        assert refused.value.argument == 'labware_id'

        assert session.settings['protocol']['labware'] == STARTING_PLATE


# ---------------------------------------------------------------------------
# The exit criterion: the Session member is the ONLY writer of the plate
# ---------------------------------------------------------------------------

_LABWARE_FACT = Words({'labware'})

# The member is the one home of the plate for every host; settings
# preparation may rewrite a retired spelling to its key before any host
# exists. A write anywhere else is a second store the API cannot see -- the
# protocol load used to be one, and it left the scope on the previous plate
# while settings named the new one.
_ALLOWED_LABWARE_WRITERS = {
    ('src/_lumascope/modules/scope_session.py', 'ScopeSession.select_labware'),
    ('src/_lumascope/modules/settings_init.py', 'normalize_loaded_settings'),
}


class TestTheSessionIsTheOnlyWriterOfThePlate:
    def test_no_other_site_writes_the_labware_key(self):
        writers = writers_of_settings_keys(_LABWARE_FACT)
        assert writers - _ALLOWED_LABWARE_WRITERS == set(), sorted(
            writers - _ALLOWED_LABWARE_WRITERS
        )

    def test_the_allowed_writers_still_write(self):
        # A pin over an empty set proves nothing: every named writer must
        # still be found writing, or the walk is broken.
        writers = writers_of_settings_keys(_LABWARE_FACT)
        assert _ALLOWED_LABWARE_WRITERS - writers == set(), sorted(
            _ALLOWED_LABWARE_WRITERS - writers
        )
