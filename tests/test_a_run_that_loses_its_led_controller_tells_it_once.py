# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run that loses its LED controller tells the person once, by its ending.

The cleanup's end-of-run LED transition once went to the lost controller:
its refusal was reported in the cleanup's summary, "Protocol cleanup
issues", and before that a second time by the IO lane as its own "Not
Connected" popup, beside the run's abort that already named the loss. The
cleanup now sends no leg to a part the run's ending names gone, so the
abort is the one telling, and the outcome names the legs not put back.

The loss is an FX2 pulled (the LS620's camera and LED are one USB device,
whose removal the driver detects). A serial LED board unplugged is not
used: when the API learns that board is gone depends on which write's
error the serial driver keeps, the serial-exchange row's subject, not this
one's.
"""

from _lumascope.modules.notification_center import Severity
from _lumascope.modules.run_events import RunEvents
from tests.test_a_command_for_absent_motion_hardware_is_refused import (
    _RUN_WAIT_S,
    _protocol,
    _session,
)


def test_an_fx2_pulled_mid_run_is_told_by_the_abort_alone(tmp_path, centre_posts):
    session = _session(tmp_path, 'LS620')
    # Two BF steps, so step 0's light is still on when step 1 begins.
    rows = [
        {**_protocol().step_row(step_index=0), 'Name': f'A1_s{i}', 'Label': f'A1_s{i}'}
        for i in range(2)
    ]

    def step_started(started):
        if started.step_index == 1:
            session.scope.simulation.remove_camera()

    try:
        centre_posts.clear()
        run = session.protocol_runner().start_protocol(
            protocol=_protocol(rows=rows, n_scans=3),
            sequence_name='pulled',
            parent_dir=str(tmp_path / 'run'),
            events=RunEvents(step_started=step_started),
        )

        outcome = run.result(timeout=_RUN_WAIT_S)
        run.files.result(timeout=_RUN_WAIT_S)

        shown = [(n.title, n.severity) for n in centre_posts if n.shown]
        assert (outcome.status, outcome.reason) == ('failed', 'hardware_disconnected')
        assert shown == [('Protocol Failed', Severity.CRITICAL)]
        assert 'Restore LED states' in outcome.cleanup_failures, outcome.cleanup_failures
    finally:
        session.shutdown()
