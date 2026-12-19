# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the REST server answers itself is a refusal, with the cause of each reason.

A request the server declines before it reaches a member -- a handle it does
not hold, a body that does not fit, a job still running, more held than it
keeps -- is a refusal: nothing broke. Its cause says whether the same request
may succeed later, read where every refusal's is read (``outcome_of``), while
the server keeps answering each with its own status.
"""

import pytest

from _lumascope.modules.exceptions import RefusalCause, ServerRefusedError
from _lumascope.modules.notification_center import OutcomeKind, outcome_of
from _lumascope.rest import problems

REQUEST, STATE, RESTART = RefusalCause.REQUEST, RefusalCause.STATE, RefusalCause.RESTART


@pytest.mark.parametrize(
    ('refusal', 'status', 'cause'),
    [
        (problems.not_found('x'), 404, REQUEST),
        (problems.invalid_request('x'), 422, REQUEST),
        (problems.method_not_allowed('x'), 405, REQUEST),
        (problems.unsupported_media_type('x'), 415, REQUEST),
        (problems.body_too_large(1), 413, REQUEST),
        (problems.body_too_slow(1, 0), 408, STATE),
        (problems.overloaded('x', 1), 503, STATE),
        (problems.too_many_handles(1), 409, STATE),
        (problems.session_closing(), 503, RESTART),
        (problems.no_frame_yet(1), 503, STATE),
    ],
    ids=lambda v: v.reason if isinstance(v, ServerRefusedError) else None,
)
def test_each_answer_is_a_refusal_with_its_cause_and_keeps_its_status(refusal, status, cause):
    outcome = outcome_of(refusal)
    assert (outcome.kind, outcome.cause) == (OutcomeKind.REFUSAL, cause)
    assert problems.refused_by_server(refusal, 'id').status == status


def test_each_reason_s_status_and_title_are_the_type_s():
    """A raise names the reason; its heading is the record's and its status the server's, one per reason.

    Every reason the record can carry is answered, so a reason given a cause
    and no status is red here, not a 500 when a client is refused with it.
    """
    expected = {
        'not_found': (404, 'Not Found'),
        'invalid_request': (422, 'Invalid Request'),
        'method_not_allowed': (405, 'Method Not Allowed'),
        'unsupported_media_type': (415, 'Unsupported Media Type'),
        'body_too_large': (413, 'Body Too Large'),
        'body_too_slow': (408, 'Body Too Slow'),
        'overloaded': (503, 'Overloaded'),
        'too_many_handles': (409, 'Too Many Handles'),
        'session_closing': (503, 'Closing'),
        'no_frame_yet': (503, 'No Frame Yet'),
        'not_stoppable': (409, 'Not Stoppable'),
        'job_running': (409, 'Job Running'),
        'idempotency_key_reused': (422, 'Idempotency Key Reused'),
        'client_not_allowed': (403, 'Client Not Allowed'),
        'wrong_host': (421, 'Wrong Host'),
        'foreign_origin': (403, 'Foreign Origin'),
        'not_allowed_on_this_server': (403, 'Not Allowed On This Server'),
    }
    assert set(expected) == set(ServerRefusedError.causes)
    answered = {}
    for reason in expected:
        refusal = ServerRefusedError(reason, 'detail')
        answered[reason] = (problems.refused_by_server(refusal, 'id').status, refusal.title)
    assert answered == expected


def test_a_reason_with_no_declared_cause_fails_where_it_is_raised():
    with pytest.raises(TypeError, match='no_such_reason'):
        ServerRefusedError('no_such_reason', 'detail')


def test_a_wait_travels_on_the_refusal_and_is_sent_as_retry_after():
    """The record says how long to wait; the answer sends it in whole seconds, rounded up, and none when no wait helps."""
    waited = problems.overloaded('x', 0.2)
    assert waited.retry_after_s == 0.2
    assert problems.refused_by_server(waited, 'id').headers == {'Retry-After': '1'}
    closing = problems.session_closing()
    assert closing.retry_after_s is None
    assert problems.refused_by_server(closing, 'id').headers == {}


def test_a_refusal_that_ends_its_connection_is_sent_with_connection_close():
    """A body the server stopped reading, and a client it does not serve: no connection is kept for either."""
    for refusal in (problems.body_too_slow(1, 0), problems.client_not_allowed('10.0.0.9')):
        assert problems.refused_by_server(refusal, 'id').headers == {'Connection': 'close'}
    for refusal in (problems.body_too_large(1), problems.not_found('x')):
        assert 'Connection' not in problems.refused_by_server(refusal, 'id').headers
