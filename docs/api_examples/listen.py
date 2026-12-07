#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Hearing what the scope and a run say, on the simulator.

Listens for outcomes and for the stage's positions, runs a scan of two
wells with a handler for each of the run's events, and polls the run's
progress while it goes. Prints what was heard.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/listen.py

The same hearing over REST, on the event stream, is ``listen.sh``.
"""

import collections
import time

from lumascope import RunEvents, ScopeSession

WELLS = ('B2', 'B3')


def main():
    session = ScopeSession.create(
        ScopeSession.load_user_settings('.'), installation_path='.', simulate=True
    )
    try:
        session.run_startup_motion()
        # A run is refused until the scope knows which objective is mounted (scan.py).
        question = session.objective_question
        if question is not None:
            session.confirm_objective(question.proposed, slot=question.turret_slot)
        scope = session.scope

        # Each listener and handler is called on the thread that sends its
        # record, so it returns promptly and never waits on the scope.
        outcomes = []
        positions = collections.defaultdict(list)
        heard = []
        session.add_outcome_listener(outcomes.append)
        scope.motion.add_position_listener(
            lambda changed: positions[changed.axis].append(changed.axis_position)
        )
        events = RunEvents(
            scan_started=lambda e: heard.append(('scan_started', e.scan_index)),
            step_started=lambda e: heard.append(('step_started', e.step_index)),
            frame_captured=lambda e: heard.append(('frame_captured', e.channel)),
            video_progress=lambda e: heard.append(('video_progress', e.phase)),  # a video step's
            scan_ended=lambda e: heard.append(('scan_ended', e.scan_index)),
            run_ended=lambda e: heard.append(('run_ended', e.outcome.status)),
            files_written=lambda e: heard.append(('files_written', e.outcome)),
        )

        # One outcome on purpose: a current past the LED board's limit is set
        # at the limit, and a notice says so. Ex488 is not in the scan.
        session.set_channel_settings('Ex488', illumination_ma=100000)
        session.set_channel_settings('BF', acquire='image', illumination_ma=5)
        protocol = session.create_empty_protocol()
        for well in WELLS:
            scope.motion.move_to_well(well)
            session.add_step(protocol, channels=('BF',))

        running = session.protocol_runner.start_single_scan(protocol, events=events)
        # A poll reads where the run has got; the handlers above heard it as it went.
        steps_seen = []
        while not running.done():
            step = running.progress().step_index
            if step is not None and step not in steps_seen:
                steps_seen.append(step)
            time.sleep(0.05)
        outcome = running.result()
        files = running.files.result(timeout=60)

        for note in outcomes:
            print(f'outcome: {note.kind} {note.reason} -- {note.title}')
        for axis, seen in sorted(positions.items()):
            print(f'position {axis}: {len(seen)} changes, last {seen[-1]}')
        for event in heard:
            print('run event:', *event)
        print(f'steps polled: {steps_seen}')
        print(f'Ended: {outcome.status}; images written: {files.written}')
        return outcomes, positions, heard, steps_seen
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
