# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A refusal's status says what a client does next, read from its type's cause.

409 when the same request can succeed later, 422 when the request must
change, 503 with no ``Retry-After`` when this server cannot do it again until
the application restarts (``RefusalCause``). The reasons here are the ones
whose answer is not the scope's passing state: an ended control session, a
shared handle, a file already at the name and a camera driver already usable
are answered again unchanged however long a client waits; a disconnected
scope, an ended motion monitor and a closing session or server are answered
so until the process restarts; a job that holds no operation is forgotten by
the same ``DELETE`` once it has ended.
"""

from __future__ import annotations

from _lumascope.modules.exceptions import (
    CameraDriverRepairRefusedError,
    ControlSessionRefusedError,
    HardwareCommandRefusedError,
    PathRefusedError,
    ServerRefusedError,
    SessionClosingError,
)
from _lumascope.rest import problems
from _lumascope.rest.problems import answered_by_member, refused_by_server

_ID = '00000000-0000-0000-0000-000000000000'


def test_each_reason_answers_the_status_its_cause_says():
    members = {
        'control_session_ended': (ControlSessionRefusedError('control_session_ended'), 422),
        'file_exists': (PathRefusedError('file_exists', 'a.txt', 'x'), 422),
        'driver_already_ours': (CameraDriverRepairRefusedError('driver_already_ours'), 422),
        'scope_disconnected': (HardwareCommandRefusedError('scope_disconnected', 'led_on'), 503),
        'monitor_ended': (HardwareCommandRefusedError('monitor_ended', 'move_z'), 503),
        'session_closing': (SessionClosingError('run'), 503),
    }
    server = {
        'handle_shared': (ServerRefusedError('handle_shared', 'x'), 422),
        'session_closing': (problems.session_closing(), 503),
        'not_stoppable': (ServerRefusedError('not_stoppable', 'x'), 409),
        'job_running': (ServerRefusedError('job_running', 'x'), 409),
    }

    # A reason both doors carry ('session_closing') is asked at each.
    answered, expected = [], []
    for door, refusals in ((answered_by_member, members), (refused_by_server, server)):
        for reason, (refusal, status) in refusals.items():
            answer = door(refusal, _ID)
            answered.append(
                (reason, answer.status, answer.body['reason'], 'Retry-After' in answer.headers)
            )
            expected.append((reason, status, reason, False))

    assert answered == expected
