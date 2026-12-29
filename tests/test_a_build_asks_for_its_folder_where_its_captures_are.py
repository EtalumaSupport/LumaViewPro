# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A build's folder is asked for where its captures are: ``PostProcessingAPI.folder_to_choose_from``.

Every window asks the person for a build's folder at the press, and opens
the question where that build's captures land: a stitch, a composite, a
video or a plugin's processing at the live folder's ``ProtocolData``, where a protocol writes its
runs; a z-projection in the one of ``Manual/Z-Stacks`` and ``ProtocolData``
there is, and at the live folder when both are there, so neither hides the
other's stacks (#629); every other build at the live folder. A folder not
there yet is never offered: the live folder stands in for it.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.exceptions import PostProcessingOperation
from _lumascope.rest.app import build_app

_FROM_PROTOCOL_DATA = (
    PostProcessingOperation.STITCH,
    PostProcessingOperation.COMPOSITE,
    PostProcessingOperation.VIDEO,
    PostProcessingOperation.PLUGIN_PROCESSING,
)


def _live(session) -> pathlib.Path:
    return pathlib.Path(session.setting('live_folder'))


def test_a_stitch_composite_video_or_plugins_processing_is_asked_for_in_protocol_data_once_it_is_there(
    sim_session,
):
    live = _live(sim_session)
    post = sim_session.post_processing
    before = {op: post.folder_to_choose_from(op) for op in _FROM_PROTOCOL_DATA}

    (live / 'ProtocolData').mkdir(parents=True)

    after = {op: post.folder_to_choose_from(op) for op in _FROM_PROTOCOL_DATA}
    assert before == dict.fromkeys(_FROM_PROTOCOL_DATA, live)
    assert after == dict.fromkeys(_FROM_PROTOCOL_DATA, live / 'ProtocolData')


def test_a_z_projection_is_asked_for_in_the_one_z_stack_folder_there_is(sim_session):
    live = _live(sim_session)
    manual = live / 'Manual' / 'Z-Stacks'
    protocol = live / 'ProtocolData'

    def ask() -> pathlib.Path:
        return sim_session.post_processing.folder_to_choose_from(
            PostProcessingOperation.Z_PROJECTION
        )

    neither = ask()
    manual.mkdir(parents=True)
    only_manual = ask()
    protocol.mkdir()
    both = ask()
    manual.rmdir()
    only_protocol = ask()

    assert (neither, only_manual, both, only_protocol) == (live, manual, live, protocol)


@pytest.mark.skipif(
    sys.platform == 'win32', reason='a mode-000 folder still lets Windows look inside it'
)
def test_a_live_folder_the_system_will_not_let_us_look_into_is_offered_as_it_is(sim_session):
    """A live folder the system refuses to look into (a share answering access
    denied) is not known to hold ``ProtocolData``: the question opens at the
    live folder, where the picker tells the person what it can, never a
    raise out of the press."""
    live = _live(sim_session)
    live.chmod(0)
    try:
        asked = sim_session.post_processing.folder_to_choose_from(PostProcessingOperation.STITCH)
    finally:
        live.chmod(0o755)

    assert asked == live


def test_every_other_build_is_asked_for_in_the_live_folder(sim_session):
    live = _live(sim_session)
    (live / 'ProtocolData').mkdir(parents=True)
    (live / 'Manual' / 'Z-Stacks').mkdir(parents=True)
    others = [
        op
        for op in PostProcessingOperation
        if op not in _FROM_PROTOCOL_DATA and op is not PostProcessingOperation.Z_PROJECTION
    ]

    asked = {op: sim_session.post_processing.folder_to_choose_from(op) for op in others}

    assert asked == dict.fromkeys(others, live)


@pytest.mark.slow
def test_a_rest_client_is_answered_the_folder_a_python_caller_is(sim_session):
    """A stitch, which has a folder of its own, and the two builds that also take one image."""
    (_live(sim_session) / 'ProtocolData').mkdir(parents=True)
    asked = (
        PostProcessingOperation.STITCH,
        PostProcessingOperation.QUICK_ENHANCE,
        PostProcessingOperation.CELL_COUNT,
    )

    with TestClient(build_app(sim_session)) as client:
        answers = {
            op: client.get(
                '/api/v1/post_processing/folder_to_choose_from', params={'operation': op}
            )
            for op in asked
        }

    assert {op: answer.status_code for op, answer in answers.items()} == dict.fromkeys(asked, 200)
    assert {op: pathlib.Path(answer.json()['host_path']) for op, answer in answers.items()} == {
        op: sim_session.post_processing.folder_to_choose_from(op) for op in asked
    }
