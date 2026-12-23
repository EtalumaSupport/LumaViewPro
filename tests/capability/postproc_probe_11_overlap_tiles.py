"""Overlapping tiled sets on one field, kept for the stitch-registration instrument.

#838 and #860 (``STITCH_REGISTRATION_PLAN_2026-10-12.md``, the #838 section)
are designed from real overlapping tiles, and none existed. This captures
one tiled scan per overlap at the field the scope is on, through the member
a protocol run reaches (``runner.start_single_scan`` on the session's own
sequenced capture config) and keeps each run folder whole. The layers named
acquire, all of them at each stop, and no other does. Autofocus is as stored,
or off with ``--no-autofocus``: a refocus between tiles changes the
magnification, and a tilted slide then looks level. Each set is then
stitched in every ``StitchMode`` and what the build answered is recorded: the
stitch's correctness is the instrument's to judge, not this probe's, so a
stitch outcome is a figure and never a check.

The overlap is written through ``set_setting``, and what each layer
acquires and its autofocus through ``set_channel_settings``, in memory only;
all are put back before the session closes and the installation's
``current.json`` is checked unchanged by the harness.

    python tests/capability/postproc_probe_11_overlap_tiles.py
    python tests/capability/postproc_probe_11_overlap_tiles.py --hardware --specimen usaf --z 7116
    python tests/capability/postproc_probe_11_overlap_tiles.py --hardware --specimen slide_a \
        --at-bookmark --layers BF Ex488 --overlaps 10 50 --no-autofocus
"""

import argparse
import pathlib
import sys

import harness
from _lumascope.modules.scope_parts import Board
from harness import HARDWARE, check, figure, hardware_session, headless_session, probe_dir, report
from runfolder import run_protocol_folder


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument(
        '--specimen', default='sim', help='names the sets: usaf, glass, plate, ronchi'
    )
    parser.add_argument(
        '--layers', nargs='+', default=['BF'], help='every layer taken at each stop, in one run'
    )
    parser.add_argument(
        '--no-autofocus',
        action='store_true',
        help='the layers are taken at the one Z, whatever their stored autofocus',
    )
    parser.add_argument('--tiling', default='3x3')
    parser.add_argument('--overlaps', type=float, nargs='+', default=[10.0, 20.0])
    parser.add_argument(
        '--z', type=float, default=None, help='the Z every layer of the sets is taken at, um'
    )
    parser.add_argument(
        '--at-bookmark',
        action='store_true',
        help="the sets are taken at the installation's X, Y and Z bookmark",
    )
    parser.add_argument(
        '--objective', default=None, help='a catalog key; selected before the sets are taken'
    )
    parser.add_argument(
        '--out',
        type=pathlib.Path,
        default=None,
        help='where the sets are kept; a temp folder if not given',
    )
    return parser.parse_args()


def _tiles(folder):
    return sorted(p for p in folder.rglob('*.tif*') if 'stitched' not in p.name.lower())


def _one_set(session, runner, live, args, overlap, here):
    from _lumascope.modules.exceptions import CaptureError
    from _lumascope.modules.image_utils import read_file_record

    name = f'{args.specimen}_{args.tiling}_{overlap:g}pct'
    session.set_setting('tiling_overlap_pct', overlap)
    # Each set under its own parent: the run folder is found as the first
    # protocol record beneath it.
    parent = live / name
    parent.mkdir()
    outcome, folder = run_protocol_folder(
        parent,
        session,
        runner,
        tiling=args.tiling,
        positions=[{'x': here.x_mm, 'y': here.y_mm, 'z': here.z_um, 'name': 'A1'}],
    )
    check(
        f'{name}: the run completed',
        outcome.status == 'completed',
        f'{outcome.status} {outcome.reason}',
    )
    check(f'{name}: a run folder was written', folder is not None)
    if folder is None:
        return
    figure(f'{name}.folder', str(folder))
    columns, rows = (int(n) for n in args.tiling.split('x'))
    tiles = _tiles(folder)
    check(
        f'{name}: one frame per tile and layer',
        len(tiles) == columns * rows * len(args.layers),
        f'{len(tiles)} frames for a {args.tiling} grid of {", ".join(args.layers)}',
    )
    if args.no_autofocus:
        z_um = {read_file_record(tile)['z_um'] for tile in tiles}
        figure(f'{name}.z_um', sorted(z_um))
    for mode in session.post_processing.stitch_modes():
        try:
            result = session.post_processing.stitch(folder, mode=mode)
        except CaptureError as error:
            figure(f'{name}.stitch.{mode}', f'{type(error).__name__}: {error}')
            continue
        figure(
            f'{name}.stitch.{mode}',
            {
                'message': result.message,
                'made': [str(p) for p in result.artifact_paths],
                'degraded': [str(p) for p in result.degraded_outputs],
            },
        )


def main():
    args = _arguments()
    live = probe_dir('overlap_tiles') if args.out is None else args.out.resolve()
    live.mkdir(parents=True, exist_ok=True)
    # Simulated, a layer beside the first acquires, so the probe sets it off
    # and back when it is not one of those named.
    session_cm = (
        hardware_session(objective=args.objective, needs=(Board.CAMERA,))
        if HARDWARE
        else headless_session(live, acquiring=(args.layers[0], harness.LED0))
    )
    with session_cm as (session, runner):
        from _lumascope.modules.acquire_mode import AcquireMode

        motion = session.scope.motion
        if args.objective is not None and not HARDWARE:
            session.select_objective(args.objective)
        if args.at_bookmark:
            # Bring-up homes every axis, so the field set in LumaViewPro is
            # handed over as its bookmark.
            figure('bookmark', str(session.bookmark))
            session.go_to_bookmark(('X', 'Y', 'Z'))
        elif not HARDWARE:
            motion.move_xy(x_um=40000.0)
            motion.move_xy(y_um=30000.0)
        if args.z is not None or (not HARDWARE and not args.at_bookmark):
            motion.move_z(args.z if args.z is not None else 1000.0)
        motion.wait_until_finished_moving(timeout_s=60)
        before = session.settings_snapshot
        overlap_before = before['tiling_overlap_pct']
        layers_before = {
            layer: {'acquire': stored['acquire'], 'autofocus': stored['autofocus']}
            for layer, stored in before.items()
            if isinstance(stored, dict)
            and 'acquire' in stored
            and (stored['acquire'] or layer in args.layers)
        }
        unknown = sorted(set(args.layers) - set(layers_before))
        if not check('every layer named is a channel of this scope', not unknown, unknown or ''):
            sys.exit(report())
        here = session.plate_position
        figure('specimen', args.specimen)
        figure('objective', session.scope.runtime_state.get_current_objective_id())
        figure('layers', args.layers)
        figure('at', {'x_mm': here.x_mm, 'y_mm': here.y_mm, 'z_um': here.z_um})
        figure('other_layers_set_off', sorted(set(layers_before) - set(args.layers)))
        try:
            for layer, stored in layers_before.items():
                taken = layer in args.layers
                session.set_channel_settings(
                    layer,
                    acquire=AcquireMode.IMAGE if taken else None,
                    autofocus=stored['autofocus'] and not (taken and args.no_autofocus),
                )
            for overlap in args.overlaps:
                _one_set(session, runner, live, args, overlap, here)
        finally:
            session.set_setting('tiling_overlap_pct', overlap_before)
            for layer, stored in layers_before.items():
                mode = stored['acquire']
                session.set_channel_settings(
                    layer,
                    acquire=AcquireMode(mode) if mode else None,
                    autofocus=stored['autofocus'],
                )
        after = session.settings_snapshot
        check(
            'the overlap, and what every layer acquires and its autofocus, are put back',
            after['tiling_overlap_pct'] == overlap_before
            and all(
                after[layer][key] == value
                for layer, stored in layers_before.items()
                for key, value in stored.items()
            ),
        )
    harness.assert_no_ui()
    sys.exit(report())


if __name__ == '__main__':
    main()
