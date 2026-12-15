# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The stage map draws a protocol's steps only on the plate they are stated against.

The map draws the scope's plate, and a click on it moves through that plate.
A protocol's step positions are stated against the protocol's own plate, and
an API caller can put a protocol on a plate the scope is not on; drawn on the
scope's plate, those positions land in the wrong wells. The map was handed a
bare frame of positions, with no plate, so it could not tell. It is now
handed the protocol, and draws its steps only when the plates match.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.coord_transformations import PlateLocation
from tests.scope_fakes import home_sim_scope
from ui.stage import Stage


CACHED = object()


def _protocol(gui_ctx, plate):
    """A protocol of two BF steps on ``plate``, built through the session as the GUI's are."""
    session = gui_ctx.session
    protocol = session.create_empty_protocol()
    for x_mm in (10.0, 20.0):
        session.add_step(
            protocol, channels=('BF',), at=PlateLocation(x_mm=x_mm, y_mm=5.0, z_um=6000.0)
        )
    if protocol.labware_id != plate:
        session.set_protocol_labware(protocol, plate)
    return protocol


@pytest.fixture
def stage(gui_ctx):
    # The template's plate, 96 well, is the scope's; homed, so a step can be added.
    home_sim_scope(gui_ctx.scope)
    built = Stage.__new__(Stage)
    built._protocol_step_locations_show = True
    return built


def _with_the_drawing_cached(stage):
    """The markers already drawn for these steps on the scope's plate."""
    stage._step_locations_fbo = CACHED


def test_steps_on_the_scopes_plate_are_drawn(stage, gui_ctx):
    stage.set_protocol_steps(_protocol(gui_ctx, '96 well microplate'))
    _with_the_drawing_cached(stage)

    assert stage.create_step_locations_fbo() is CACHED


def test_steps_on_another_plate_are_not_drawn_on_this_one(stage, gui_ctx):
    stage.set_protocol_steps(_protocol(gui_ctx, '6 well microplate'))
    _with_the_drawing_cached(stage)

    assert stage.create_step_locations_fbo() is None


def test_new_steps_are_drawn_anew_and_the_toggle_reuses_the_drawing(stage, gui_ctx):
    # The drawing is reused until the steps it shows change: their one writer,
    # set_protocol_steps, clears it. Turning the markers off and on changes
    # nothing the drawing holds.
    stage.set_protocol_steps(_protocol(gui_ctx, '96 well microplate'))
    _with_the_drawing_cached(stage)

    stage.show_protocol_steps(False)
    stage.show_protocol_steps(True)
    assert stage.create_step_locations_fbo() is CACHED

    stage.width, stage.height = 200, 100  # the fixture's stage was never laid out
    stage.set_protocol_steps(_protocol(gui_ctx, '96 well microplate'))
    assert stage.create_step_locations_fbo() is not CACHED
