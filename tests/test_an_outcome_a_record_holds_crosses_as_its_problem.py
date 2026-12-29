# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An outcome a record holds crosses a wire as a call's problem carries it.

The status record holds the refusal a run would get now, and the firmware
offer the outcome of the install at the start, a notice or a fault; a
client reads each as it reads a call that ended in one: ``kind``,
``reason``, ``title``, ``detail`` and ``remedy``, beside the fields the
outcome's type publishes. Those are the problem's keys less the three only
an answer has (``type``, ``status``, ``instance``), composed once
(``wire_encoding.outcome_fields``) for both. In the same process the record
keeps the exception itself, and the OpenAPI description names an outcome's
model where a type says one is sent.
"""

from __future__ import annotations

import pathlib

from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.modules import wire_encoding
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    FirmwareUpdatedNotice,
    ProtocolRunRefusedError,
    Remedy,
    RemedyName,
)
from _lumascope.modules.scope_parts import Board
from _lumascope.rest.problems import answered_by_member
from _lumascope.rest.routes import OutcomeAnswer, answer_type


def _encoded(value: object) -> object:
    def refuse(v: object) -> object:
        raise AssertionError(f'{v!r} is no outcome')

    return wire_encoding.encode(value, live_folder=pathlib.Path(), handle=refuse, job=refuse)


def _problem_less_answer_keys(exception: Exception) -> dict:
    body = dict(answered_by_member(exception, '00000000-0000-0000-0000-000000000000').body)
    for key in ('type', 'status', 'instance'):
        del body[key]
    return body


def test_a_held_refusal_carries_its_problems_keys():
    refusal = ProtocolRunRefusedError(
        'files_writing_stalled',
        "A protocol's files have stopped writing.",
        remedy=Remedy(RemedyName.RECOVER_FILE_WRITER, 'Recover', 'Wait'),
    )

    sent = _encoded(refusal)

    assert sent == _problem_less_answer_keys(refusal)
    assert sent['kind'] == 'refusal'
    assert sent['reason'] == 'files_writing_stalled'
    assert sent['detail'] == "A protocol's files have stopped writing."
    assert sent['remedy'] == {
        'name': 'recover_file_writer',
        'confirm_text': 'Recover',
        'cancel_text': 'Wait',
    }


def test_a_held_refusal_carries_the_fields_its_type_publishes():
    refusal = ArgumentRefusedError('not_a_number', argument='illumination_ma', value='bright')

    sent = _encoded(refusal)

    assert sent == _problem_less_answer_keys(refusal)
    assert sent['argument'] == 'illumination_ma'


def test_a_held_notice_and_a_held_fault_cross_as_a_refusal_does():
    notice = FirmwareUpdatedNotice(
        board=Board.LED, build='abc1234', backup=pathlib.Path('backups', 'led')
    )
    fault = FirmwareUpdateFailedError('install_failed', 'the write failed', board='led')

    sent = {'notice': _encoded(notice), 'fault': _encoded(fault)}

    assert sent['notice']['kind'] == 'notice'
    assert sent['notice']['reason'] == 'firmware_updated'
    assert sent['notice']['detail'] == str(notice)
    assert sent['fault']['kind'] == 'fault'
    assert sent['fault']['reason'] == 'install_failed'
    assert sent['fault']['detail'] == str(fault)


def test_in_the_same_process_the_record_keeps_the_exception():
    refusal = ProtocolRunRefusedError('already_running', 'A run is in progress.')

    assert wire_encoding.plain({'run_refused': refusal}) == {'run_refused': refusal}


def test_the_description_names_an_outcomes_model():
    alternatives = wire_encoding.outbound(
        'ProtocolRunRefusedError | None',
        wire_encoding.project_classes(),
        wire_encoding.project_aliases(),
    )

    assert [a.form for a in alternatives] == [wire_encoding.OUTCOME, wire_encoding.SCALAR]
    assert answer_type(alternatives[:1]) is OutcomeAnswer
