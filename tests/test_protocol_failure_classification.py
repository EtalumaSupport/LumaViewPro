# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The one judge of a run's faults, ``ending_of_a_run_fault``, and the run loop that ends a run on it.

Disconnected hardware, a lost position, the stage's interlock and a STOP
end the run, through one notification path; anything else with the
hardware present is transient, which inside a step is the step's to try
again (``tests/test_a_step_that_meets_a_fault_is_tried_once_more.py``, end
to end on the simulator). A non-``LumascopeError`` is our own defect and
ends the run at once as a crash.

Before this, ``scan_loop`` caught every exception and fired a
"Protocol scan stopped" popup, then returned normally, and the outer loop
counted the scan and re-ran it every period on the same fault.
"""

from __future__ import annotations

from _lumascope.drivers.exceptions import BoardPortFailedError
from _lumascope.modules.exceptions import INTERNAL_FAULT_SENTENCE
from _lumascope.modules.scope_parts import Board


class TestRunLoopInnerClassifiesByConnection:
    """A fault met with a part disconnected ends the run, aborted once, told
    through the fatal funnel alone."""

    def _drive_failing_run_loop(self, centre_posts, *, connected):
        """run_loop on a runner whose every scan raises; classification
        is steered by the mocked unconnected_parts."""

        from _lumascope.modules.notification_center import Severity
        from tests.protocol_drives import protocol_step, run_loop_ready_runner

        # Both channels, so "exactly one popup" counts them all: the fatal
        # funnel posts at critical severity, a run's other failures at error.
        # Capturing one channel would let a second popup on the other slip
        # past unseen.
        runner = run_loop_ready_runner(protocol_step())
        runner._protocol.step_row.side_effect = BoardPortFailedError('serial dropped mid-step')
        runner._scope.unconnected_parts = () if connected else (Board.CAMERA,)
        runner._run_loop_executor.run_loop(runner._last_run())
        captured = [
            (n.category, n.title, n.message)
            for n in centre_posts
            if n.severity in (Severity.ERROR, Severity.CRITICAL)
        ]
        return runner, captured

    def test_disconnect_aborts_with_classified_notification(self, centre_posts):
        from _lumascope.modules.protocol_state_machine import ProtocolState

        runner, captured = self._drive_failing_run_loop(centre_posts, connected=False)
        # The abort and its popup both come from the fatal-abort funnel, which
        # this harness holds as a mock -- so the observable here is the one
        # call into it, carrying the cause. The popup the funnel then posts is
        # pinned by the funnel's own ordering test.
        aborts = runner._image_writer._abort_run_fatal.call_args_list
        assert len(aborts) == 1, (
            f'a disconnect must abort the run exactly once; got {len(aborts)} calls'
        )
        ending, _domain = aborts[0].args
        reason, message = ending.reason, ending.message
        assert reason == 'camera_disconnected', (
            f'the abort must name the disconnect as its cause; got {aborts[0].args}'
        )
        assert 'camera disconnected' in message, (
            f'the message the user reads must name what disconnected; got {message!r}'
        )
        assert captured == [], (
            f'the funnel posts the disconnect popup; a site posting its own too '
            f'would show the user two dialogs for one fault. Got {captured}'
        )
        assert runner._state == ProtocolState.ERROR, (
            'a disconnect mid-scan must land the run in ERROR'
        )
        assert runner._protocol.step_row.call_count == 1, (
            'a fatal failure must abort, not retry the scan'
        )
        assert runner._cleanup.called


class TestOurOwnDefectEndsTheRunAtOnce:
    """An exception that is not a ``LumascopeError`` is LumaViewPro's own
    defect: no retry cures it, so the run ends at once as ``run_loop_crashed``,
    asked before the lost-part and lost-position checks, which would read
    what the defect left behind (a motion door sets the axis UNKNOWN on its
    way out). Every outcome the API reports keeps the classification."""

    @staticmethod
    def _run(raised, *, lost_axes=None):

        from tests.protocol_drives import protocol_step, run_loop_ready_runner

        runner = run_loop_ready_runner(protocol_step())
        runner._protocol.step_row.side_effect = raised
        runner._scope.unconnected_parts = ()
        runner._scope.motion.axes_without_position = lost_axes or {}
        runner._run_loop_executor.run_loop(runner._last_run())
        return runner

    def test_a_defect_that_left_an_axis_unknown_ends_as_a_crash_not_a_lost_position(self):
        from _lumascope.modules.axes import AxisState

        # a stand-in by design: the defect's own trace, an axis a motion
        # door set UNKNOWN on its way out, which this mock scope cannot leave
        runner = self._run(TypeError('scripted defect'), lost_axes={'Z': AxisState.UNKNOWN})

        ((ending, _domain),) = [
            c.args for c in runner._image_writer._abort_run_fatal.call_args_list
        ]
        assert ending.reason == 'run_loop_crashed'
        assert INTERNAL_FAULT_SENTENCE in ending.message
        assert runner._protocol.step_row.call_count == 1, 'a defect is not retried'

    def test_the_apis_routine_failures_are_transient(self):
        """A step that meets one is tried again, never the run ended."""
        from _lumascope.modules.exceptions import HardwareCommandRefusedError, MoveWaitExpiredError
        from _lumascope.modules.protocol_run_loop import ending_of_a_run_fault

        from tests.protocol_drives import protocol_step, run_loop_ready_runner

        runner = run_loop_ready_runner(protocol_step())
        runner._scope.unconnected_parts = ()
        runner._scope.motion.axes_without_position = {}
        endings = {
            type(raised).__name__: ending_of_a_run_fault(runner, raised)
            for raised in (
                HardwareCommandRefusedError('position_unread', 'move_z'),
                MoveWaitExpiredError('Z', 'still_moving'),
            )
        }

        assert endings == dict.fromkeys(endings), endings


class TestScanLoopBehaviorPreserved:
    """Sanity: scan_loop still runs the iteration body after the refactor."""

    def test_scan_loop_still_calls_scan_iterate(self):
        from tests.protocol_drives import protocol_step, scan_ready_runner

        runner = scan_ready_runner(protocol_step())
        runner._step_executor.scan_loop(at_first_step=True)
        assert runner._protocol.step_row.called, (
            'scan_loop must drive scan_iterate (which fetches the step row)'
        )
        assert not runner._scan_in_progress.is_set(), 'the single-step scan must run to completion'
