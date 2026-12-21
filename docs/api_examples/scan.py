#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A scan of two wells whose images are kept, on the simulator.

Builds a protocol with a brightfield step at each of two wells, runs it once,
and reads how it ended. A run lets go of the scope before its images are all
on disk, so this waits for its files too, then lists the run's folder under
the live folder. Prints what it captured and the files it kept.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/scan.py

The same scan over REST is ``scan.sh``.
"""

from lumascope import RunStatus, ScopeSession

WELLS = ('B2', 'B3')


def main():
    session = ScopeSession.create(
        ScopeSession.load_user_settings('.'), installation_path='.', simulate=True
    )
    try:
        session.startup_motion()
        # A new install has not been told which objective is mounted, and a
        # saved still and a run are refused until it has. Answer with the
        # objective in the light path (on the simulator, the one it proposes).
        question = session.objective_question
        if question is not None:
            session.confirm_objective(question.proposed, slot=question.turret_slot)
        scope = session.scope

        # The channels set to acquire are the ones a step captures; a step
        # is added where the stage is, on the protocol's plate.
        session.set_channel_settings('BF', acquire='image', illumination_ma=5)
        protocol = session.create_empty_protocol()
        for well in WELLS:
            scope.motion.move_to_well(well)
            session.add_step(protocol, channels=('BF',))

        runner = session.protocol_runner
        started = runner.start_single_scan(protocol)

        # A run ends with an outcome; it does not raise. Its images keep
        # writing after it lets go of the scope, and the next run waits for
        # them, so the files are their own wait.
        outcome = started.result(timeout=120)
        files = started.files.result(timeout=60)
        run_dir = files.run_dir
        print(f'Ended: {outcome.status} ({outcome.reason}) -- {outcome.message}')
        if outcome.status is not RunStatus.COMPLETED:
            raise SystemExit(f'the run ended {outcome.status}: {outcome.message}')
        print(f'Captured {outcome.captures.captured} of {outcome.captures.asked}')
        print(f'Images written: {files.written}, in {run_dir}')
        for path in sorted(run_dir.iterdir()):
            print(f'  {path.name}')
        return outcome, files, run_dir
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
