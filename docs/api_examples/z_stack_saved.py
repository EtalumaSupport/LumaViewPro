#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A saved z-stack, on the simulator.

A z-stack is a run: its range, step and reference -- whether the stage's
position is the stack's top, center or bottom -- are settings, and it saves a
slice per step around where the stage is. This sets a 20 um stack in 5 um
steps centered on the stage, runs it on brightfield over well B2, waits for
its slices to be written, and prints each slice's file. Each file carries
its own record, its Z among it, which Fiji and other Bio-Formats readers show.
Then it builds the stack's maximum projection, one image whose every pixel is
the brightest that pixel is in any slice, into the run's folder, and prints
its file.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/z_stack_saved.py

The same stack over REST is ``z_stack_saved.sh``.
"""

from lumascope import RunStatus, ScopeSession, ZProject, ZProjectMethod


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
        scope.motion.move_to_well('B2')

        # The stack's extent and step, and where the stage sits in it.
        session.set_setting('zstack.range_um', 20.0)
        session.set_setting('zstack.step_size_um', 5.0)
        session.set_setting('zstack.position', 'center')
        session.set_channel_settings('BF', illumination_ma=5)

        runner = session.protocol_runner
        stacking = runner.start_zstack('BF')
        outcome = stacking.result(timeout=120)
        files = stacking.files.result(timeout=60)
        run_dir = files.run_dir
        print(f'Ended: {outcome.status} ({outcome.reason}) -- {outcome.message}')
        if outcome.status is not RunStatus.COMPLETED:
            raise SystemExit(f'the run ended {outcome.status}: {outcome.message}')
        print(f'Slices written: {files.written}, in {run_dir}')

        slices = sorted(run_dir.glob('*.tiff'))
        for path in slices:
            print(f'  {path.name}')

        # A build reads the run's folder and writes into it, under ZProject/.
        built = session.post_processing.build(run_dir, zproject=ZProject(method=ZProjectMethod.MAX))
        projection = built.built[0].result.artifact_paths[0]
        print(f'Maximum projection: {projection.relative_to(run_dir)}')
        return outcome, files, slices, projection
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
