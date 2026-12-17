"""P10: a run turns the turret to each step's objective itself, and each file records its own scale.

Two BF steps at the stage's present position, the first on an objective in
another slot than the light path's and the second back on the one in the
light path, so the run must turn the turret before each, in a time-lapse of
two scans: the second scan starts with the turret where the first left it.
The run's turret moves are observed at the motion API's public member, and
each saved file's pixel size is read back and compared with its own
objective's. On hardware the turret is the only axis that moves, and the
operator can watch it turn four times.

    python tests/capability/motion_p10_run_turns_the_turret.py             # a simulated LS850T
    python tests/capability/motion_p10_run_turns_the_turret.py --hardware  # the connected scope

The hardware run needs two turret slots assigned to objectives of different
scale in the installation's current.json.
"""

import datetime
import threading
import traceback

import pandas as pd

from harness import HARDWARE, SCRATCH, check, figure, hardware_session, headless_session, report
from _lumascope.modules.scope_parts import Board

from _lumascope.modules.lumascope_api.illumination import LedState
from tests.protocol_fixtures import protocol_of

# A run's scans are its duration over its period, whole
# (`Protocol.num_scans`): two, the second a period after the first.
SCANS = 2
PERIOD = datetime.timedelta(seconds=30.0)
DURATION = SCANS * PERIOD
RUN_TIMEOUT_S = 180.0


def _step(name, objective, slot, index, position, layer):
    # A step as Add Step builds one: no tile, no z-stack (-1), so the run
    # treats each as its own step and does not hold the LED across them,
    # and the turret slot it was made at.
    return {
        'Name': name,
        'X': position.x_mm,
        'Y': position.y_mm,
        'Z': position.z_um,
        'Auto_Focus': False,
        'channel': 'BF',
        'False_Color': False,
        'Illumination': layer['illumination_ma'],
        'Gain': layer['gain_db'],
        'Auto_Gain': False,
        'Exposure': layer['exposure_ms'],
        'Sum': 1,
        'Objective': objective,
        'Well': '',
        'Tile': '',
        'Z-Slice': -1,
        'Custom Step': True,
        'Tile Group ID': -1,
        'Z-Stack Group ID': -1,
        'Acquire': 'image',
        'Video Config': {'duration': 1.0, 'fps': 5},
        'Step Index': index,
        'Auto_Named': False,
        'Label': name,
        'Channel Group ID': 0,
        'Turret Slot': slot,
        'Z-Stack Offset': 0.0,
    }


def _expected_pixel_size(session, objective_id):
    import _lumascope.modules.common_utils as common_utils

    focal_length = session.scope.objectives[objective_id].focal_length_mm
    return round(
        common_utils.get_pixel_size(
            focal_length=focal_length,
            binning_size=session.scope.camera.read_binning(),
            capabilities=session.scope.capabilities,
        ),
        common_utils.max_decimal_precision('pixel_size'),
    )


def main():
    from _lumascope.modules.image_utils import read_pixel_size_um
    from _lumascope.modules.protocol import Protocol
    from _lumascope.modules.run_events import RunEvents

    session_cm = (
        hardware_session(needs=(Board.CAMERA,))
        if HARDWARE
        else headless_session(SCRATCH / 'p10_live', microscope='LS850T')
    )
    with session_cm as (session, runner):
        motion = session.scope.motion
        if not HARDWARE:
            # The hardware bring-up turns the turret to slot 1; the simulated
            # session's home leaves it in no known slot.
            motion.home('T')
            motion.move_turret(1)
        slots = {
            slot: objective for slot, objective in session.turret_objectives.items() if objective
        }
        start_slot = motion.turret_status.slot
        figure('turret slots assigned', slots)
        figure('turret slot at start', start_slot)
        here = slots.get(start_slot)
        others = (
            [
                slot
                for slot, objective in slots.items()
                if _expected_pixel_size(session, objective) != _expected_pixel_size(session, here)
            ]
            if here
            else []
        )
        if not check(
            'the light path holds an assigned objective', here is not None, f'slot {start_slot}'
        ):
            return
        if not check(
            'another slot holds an objective of a different scale', bool(others), str(slots)
        ):
            return
        away_slot = others[0]
        away = slots[away_slot]

        labware = session.settings['protocol']['labware']
        position = session.plate_position
        figure('step position (plate mm, z um)', position)
        layer = session.settings['BF']
        protocol = protocol_of(
            config={
                'version': Protocol.CURRENT_VERSION,
                'steps': pd.DataFrame(
                    [
                        _step('away', away, away_slot, 0, position, layer),
                        _step('back', here, start_slot, 1, position, layer),
                    ]
                ),
                'period': PERIOD,
                'duration': DURATION,
                'labware_id': labware,
                'file_name_prefix': '',
                'tiling': '1x1',
            },
        )

        turned_to = []
        real_move_turret = motion.move_turret

        lit_at_turn = []
        illumination = session.scope.illumination

        def _observed_move_turret(slot, restore_z=True):
            lit_at_turn.append(
                sorted(str(r.channel) for r in illumination.led_states if r.state is LedState.LIT)
            )
            real_move_turret(slot=slot, restore_z=restore_z)
            turned_to.append((slot, motion.turret_status.slot))

        motion.move_turret = _observed_move_turret
        run_parent = SCRATCH / 'p10_runs'
        files_written = threading.Event()
        scans_started = []
        try:
            outcome = runner.start_protocol(
                protocol,
                parent_dir=str(run_parent),
                events=RunEvents(
                    scan_started=lambda started: scans_started.append(started.scan_index),
                    files_written=lambda _written: files_written.set(),
                ),
            )
            result = outcome.result(timeout=RUN_TIMEOUT_S)
        finally:
            del motion.move_turret
        figure('run result', None if result is None else (result.status, result.reason))
        check('the run completed', result is not None and result.status == 'completed')
        check("the run's files were written", files_written.wait(15.0))
        check(f'the run made {SCANS} scans', len(scans_started) == SCANS, str(scans_started))

        figure('turret moves (asked, landed)', turned_to)
        expected_slots = [away_slot, start_slot] * SCANS
        check(
            "the run turned the turret to each step's slot, in order",
            [asked for asked, _ in turned_to] == expected_slots,
            f'expected {expected_slots}',
        )
        check(
            'each turret move landed on the slot it asked for',
            all(asked == landed for asked, landed in turned_to),
        )
        check('the turret ends on the slot it started on', motion.turret_status.slot == start_slot)
        figure('channels lit as each turret move starts', lit_at_turn)
        check('no LED is lit as a turret move starts', lit_at_turn and not any(lit_at_turn))

        files = sorted(run_parent.rglob('*.tiff'))
        figure('files', [f.name for f in files])
        # Each step's label begins its files' names; the objective's short
        # name in them is the writer's, not the catalogue key.
        for label, objective in (('away', away), ('back', here)):
            named = [f for f in files if f.name.startswith(f'{label}_')]
            if not check(
                f'one file a scan names {objective}',
                len(named) == SCANS,
                str([f.name for f in named]),
            ):
                continue
            recorded = [read_pixel_size_um(f) for f in named]
            expected = _expected_pixel_size(session, objective)
            figure(f'{objective} pixel sizes (recorded, expected) um', (recorded, expected))
            check(
                f'each {objective} file records its own scale',
                all(r == expected for r in recorded),
            )


if __name__ == '__main__':
    import sys

    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
