"""The lens-distortion instrument over tiled sets and ruling stills, and what each value leaves.

#838 and #860 are stitched from tiles the lens bends; the correction is
planned from this probe's report (``LENS_DISTORTION_PLAN_2026-11-03.md``;
``lens_instrument`` holds what it computes). It reads files and moves
nothing.

A corpus is a folder of run folders, as probe 11 leaves them: each tiled
scan of one field in one layer is a set, read through the stitch's own folder
loader and named for the folder probe 11 made for it, with its layer when the
run took more than one. Ruling stills are given as the ruling's lines per
millimetre and the files fitted together, one still or several, the lines
along X and along Y in any order.

The report has, for each objective:

* what each set measures: k, the centre with a tilt term and without, how
  well they are known, the um per pixel, and whether the set may judge;
* every value against every set it was not measured from, by the bend it
  leaves along that set's seams;
* the choice a stitch would make on each set, whole and thinned, against the
  shipped value: the fit of the set named with ``--shipped`` (one per
  objective), else the objective's first set that may judge.

With no corpus and no stills it measures synthetic sets of a known lens, the
form every probe runs in under the simulator.

    python tests/capability/postproc_probe_13_lens_distortion.py CORPUS --pitch-um 2.0
    python tests/capability/postproc_probe_13_lens_distortion.py CORPUS --ruling 100 x.tiff y.tiff
    python tests/capability/postproc_probe_13_lens_distortion.py
"""

import argparse
import dataclasses
import pathlib
import sys

import harness
from harness import check, figure, make_session, report

import lens_instrument as li


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('corpus', type=pathlib.Path, nargs='?', default=None)
    parser.add_argument(
        '--ruling',
        nargs='+',
        action='append',
        default=[],
        metavar=('LINES_PER_MM', 'STILL'),
        help='stills of one ruling through one objective, fitted together; repeatable',
    )
    parser.add_argument(
        '--shipped', nargs='+', default=[], help='the sets whose fits stand for the shipped values'
    )
    parser.add_argument(
        '--pitch-um',
        type=float,
        default=None,
        help="the camera's own pixel, for k in the image plane; the files do not state it",
    )
    parser.add_argument('--out', type=pathlib.Path, default=None)
    args = parser.parse_args()
    if any(len(r) < 2 for r in args.ruling):
        parser.error('--ruling takes the lines per millimetre, then at least one still')
    return args


@dataclasses.dataclass(frozen=True)
class _Value:
    """A correction and where it came from, for the objective it was measured through."""

    name: str
    objective: str
    correction: li.Correction
    frame: tuple[int, int]


def _objective_name(record):
    return record['objective'].get('short_name') or record['objective'].get('id') or 'unknown'


def _tile_sets(session, folder):
    """Each tiled set of a run folder, where the files say the stage stood."""
    import numpy as np

    import _lumascope.modules.image_utils as image_utils
    from _lumascope.modules.common_utils import PostFunction
    from _lumascope.modules.protocol_post_processing_helper import ProtocolPostProcessingHelper

    loaded = ProtocolPostProcessingHelper().load_folder(
        path=folder, tiling_grids=session.scope.protocols.tiling_grids()
    )
    if loaded['status'] is False:
        raise RuntimeError(f'{folder}: {loaded["message"]}')
    df = loaded['images_df']
    df = df[df[PostFunction.STITCHED.value] == False]  # noqa: E712 -- pandas mask
    groups = list(df.groupby(['Tile Group ID', 'channel'], sort=False))
    for (_, layer), rows in groups:
        paths = [loaded['root_path'] / name for name in rows['Filepath']]
        records = [image_utils.read_file_record(path) for path in paths]
        shared = image_utils.agreed_facts(records)
        um_per_px, binning = shared['pixel_size_um'], shared.get('binning', 1)
        at = np.array([[r['plate_pos_mm']['x'], r['plate_pos_mm']['y']] for r in records])
        # As overlap_stitcher lays them out: the frame's x runs against the plate's.
        stage_px = (at - at[0]) * [-1000, 1000] / (um_per_px / binning)
        yield li.TileSet(
            name=folder.parent.name + (f'_{layer}' if len(groups) > 1 else ''),
            images=[
                image_utils.load_pixels(path, collapse_legacy_false_color=False)[0]
                for path in paths
            ],
            stage_px=stage_px,
            um_per_px=um_per_px / binning,
            binning=binning,
            objective=_objective_name(records[0]),
            layer=str(layer),
        )


def _lens_words(correction, frame):
    """k and the centre as a person finds it in the frame: from its top left corner."""
    x, y = correction.cx + (frame[0] - 1) / 2, correction.cy + (frame[1] - 1) / 2
    return f'{correction.k:+.5f} ({x:.0f}, {y:.0f})'


def _measure_set(tiles, args, lines):
    seams = li.match(tiles)
    measured = li.measure(seams, tiles.stage_px, tiles.frame)
    facts = {
        'objective': tiles.objective,
        'layer': tiles.layer,
        'seams': len(seams),
        'patches': sum(len(s.p) for s in seams),
        'may_judge': measured.trusted,
        'why_not': measured.why,
    }
    row = [tiles.name, tiles.layer, f'{facts["seams"]} / {facts["patches"]}']
    if measured.fit is None:
        figure(f'{tiles.name}.lens', facts)
        lines.append(f'| {" | ".join([*row, measured.why, *["-"] * 7])} |')
        return measured
    fit = measured.fit
    tilted = li.fit_seams(seams, tiles.stage_px, tiles.frame, with_tilt=True)
    scale = li.stage_scale(tiles, measured)
    own = li.bend_left(fit.correction, seams, tiles.frame)
    none = li.bend_left(li.UNCORRECTED, seams, tiles.frame)
    facts |= {
        'k': fit.correction.k,
        'centre_from_middle_px': (fit.correction.cx, fit.correction.cy),
        'sd': dataclasses.astuple(fit.sd),
        'own_error_px': measured.own_error_px,
        'with_tilt': {
            'k': tilted.correction.k,
            'centre_from_middle_px': (tilted.correction.cx, tilted.correction.cy),
            'tilt_per_half_width': tuple(map(float, tilted.tilt)),
            'bend_from_the_fit_without_px': li.bend_between(
                tilted.correction, fit.correction, measured.whole_seams, tiles.frame
            ),
        },
        'left_uncorrected_rms_p95_px': none,
        'left_by_its_own_fit_rms_p95_px': own,
        'scale': scale,
    }
    image_plane = '-'
    if args.pitch_um is not None:
        k_mm2 = li.image_plane_k(fit.correction.k, tiles.frame[0], args.pitch_um)
        facts['k_per_mm2_image_plane'] = k_mm2
        image_plane = f'{k_mm2:+.6f}'
    figure(f'{tiles.name}.lens', facts)
    row += [
        _lens_words(fit.correction, tiles.frame),
        image_plane,
        _lens_words(tilted.correction, tiles.frame),
        f'{measured.own_error_px:.2f}',
        'yes' if measured.trusted else 'no',
        f'{none[0]:.2f} / {none[1]:.2f}',
        f'{own[0]:.2f} / {own[1]:.2f}',
        '-'
        if scale is None
        else f'{scale["um_per_px"]:.5f} (file {scale["recorded_um_per_px"]:.5f})',
    ]
    lines.append(f'| {" | ".join(row)} |')
    return measured


def _ruling_value(number, lines_per_mm, stills, args, lines):
    """The stills of one ruling, fitted alone and together."""
    import _lumascope.modules.image_utils as image_utils

    paths = [pathlib.Path(s).resolve() for s in stills]
    records = [image_utils.read_file_record(p) for p in paths]
    objectives = {_objective_name(r) for r in records}
    name = f'ruling {number}'
    if not check(f'{name}: every still is through one objective', len(objectives) == 1, objectives):
        return None
    edges = [
        li.ruling_edges(
            image_utils.load_pixels(path, collapse_legacy_false_color=False)[0],
            record.get('binning') or 1,
        )
        for path, record in zip(paths, records, strict=True)
    ]
    recorded = records[0]['pixel_size_um'] / (records[0].get('binning') or 1)
    together = li.fit_ruling(edges)
    fits = {'together': together}
    if len(edges) > 1:
        # By its place in the command: two folders hold stills of one name.
        fits |= {
            f'{n}: {p.name}': li.fit_ruling([e])
            for n, (p, e) in enumerate(zip(paths, edges, strict=True), 1)
        }
    both = len({e.lines_along_y for e in edges}) == 2
    if both:
        fits['together, tilt free'] = li.fit_ruling(edges, with_tilt=True)
    frame = edges[0].frame
    objective = objectives.pop()
    lines += [
        f'\n#### {name}: {objective}, {lines_per_mm:g} lines/mm'
        + ('' if both else ' (one direction of line only)'),
        '',
        '| fit | k (centre) | um per pixel, each still | file | rotation, deg | residual, px | straight lines, px |',
        '|---|---|---|---|---|---|---|',
    ]
    for label, fit in fits.items():
        scales = [1000 / lines_per_mm / period for period in fit.period_px]
        lines.append(
            f'| {label} | {_lens_words(fit.correction, frame)} | '
            f'{", ".join(f"{s:.5f}" for s in scales)} | {recorded:.5f} | '
            f'{", ".join(f"{r:+.3f}" for r in fit.rotation_deg)} | '
            f'{fit.residual_median_px:.3f} | {fit.straight_residual_median_px:.3f} |'
        )
        figure(f'{name}.{label}', dataclasses.asdict(fit) | {'um_per_px': scales})
    if args.pitch_um is not None:
        figure(
            f'{name}.k_per_mm2_image_plane',
            li.image_plane_k(together.correction.k, frame[0], args.pitch_um),
        )
    return _Value(name, objective, together.correction, frame)


def _judged(sets, values, lines):
    """Every value against every set it was not measured from."""
    lines += [
        '\n#### The bend each value leaves, 95th percentile, px at binning 1',
        '',
        f'Good enough at {li.MARK_PX} px. A set that may not judge says so.',
        '',
        f'| value | {" | ".join(sets)} |',
        f'|---|{"---|" * len(sets)}',
    ]
    for value in values:
        cells = []
        for name, measured in sets.items():
            if name == value.name:
                cells.append('its own')
            elif measured.frame != value.frame:
                cells.append('another frame size')
            else:
                bend = li.judge(value.correction, measured)
                figure(f'{value.name}.on.{name}', bend)
                cells.append('may not judge' if bend is None else f'{bend:.2f}')
        lines.append(f'| {value.name} | {" | ".join(cells)} |')


def _choices(sets, shipped, lines):
    """What a stitch would use on each set and on the set thinned, against the shipped value.

    How much worse the kept value is than the shipped one is told against
    the whole set's own fit, so only for a set that may judge.
    """
    lines += [
        f"\n#### The choice a stitch would make, the shipped value {shipped.name}'s",
        '',
        '| set | content | kept | kept bends | shipped bends | worse by |',
        '|---|---|---|---|---|---|',
    ]
    for name, whole in sets.items():
        if whole.frame != shipped.frame:
            continue
        for how in ('all of it', *li.THINNINGS):
            measured = whole
            if how != 'all of it':
                measured = li.measure(li.thinned(whole.seams, how), whole.stage_px, whole.frame)
            kept, which = li.choose(measured, shipped.correction)
            bends = li.judge(kept, whole), li.judge(shipped.correction, whole)
            told = ['-'] * 3
            if None not in bends:
                told = [f'{b:.2f}' for b in (*bends, bends[0] - bends[1])]
            figure(f'{name}.choice.{how}', {'kept': which, 'bends_px': bends, 'why': measured.why})
            lines.append(f'| {name} | {how} | {which} | {" | ".join(told)} |')


def _shipped_value(values, asked, sets):
    named = [v for v in values if v.name in asked]
    return next(iter(named or [v for v in values if v.name in sets and sets[v.name].trusted]), None)


def _synthetic_sets():
    """A known lens at two overlaps, and a field with nothing in it."""
    lens = li.Correction(-0.0035, -6.0, 73.0)
    return lens, [
        li.synthetic_tiles(lens, overlap=0.1),
        li.synthetic_tiles(lens, overlap=0.5, seed=1),
        li.synthetic_tiles(lens, content='nothing'),
    ]


def main():
    args = _arguments()
    out = args.out.resolve() if args.out else harness.probe_dir('lens_distortion')
    out.mkdir(parents=True, exist_ok=True)
    session, _live = make_session('lens_distortion')
    try:
        truth = None
        if args.corpus is not None:
            folders = sorted(p.parent for p in args.corpus.resolve().rglob('protocol_record.tsv'))
            check('the corpus holds tiled sets', bool(folders), str(args.corpus))
            loaded = (tiles for folder in folders for tiles in _tile_sets(session, folder))
        elif args.ruling:
            loaded = ()
        else:
            truth, loaded = _synthetic_sets()

        header = [
            '| set | layer | seams / patches | k (centre) | k per mm2, image plane | with a tilt term | own fit known to, px | may judge | left uncorrected, rms / 95 % | left by its own fit | um per pixel by the stage |',
            '|' + '---|' * 11,
        ]
        rows, by_objective, names = {}, {}, set()
        # A set at a time: the tiles are dropped once matched.
        for tiles in loaded:
            measured = _measure_set(tiles, args, rows.setdefault(tiles.objective, []))
            check(f'{tiles.name}: no other set has its name', tiles.name not in names)
            by_objective.setdefault(tiles.objective, {})[tiles.name] = measured
            names.add(tiles.name)
        rulings, ruling_lines = [], {}
        for number, (lines_per_mm, *stills) in enumerate(args.ruling, 1):
            lines = []
            value = _ruling_value(number, float(lines_per_mm), stills, args, lines)
            if value is not None:
                rulings.append(value)
                ruling_lines.setdefault(value.objective, []).extend(lines)
        missing = sorted(set(args.shipped) - names)
        check('every set named as shipped is in the corpus', not missing, ', '.join(missing))

        lines = ['# Lens distortion report', '', 'Pixels are at binning 1, in the frame as saved.']
        for objective in sorted({*by_objective, *ruling_lines}):
            lines.append(f'\n## {objective}')
            lines += ruling_lines.get(objective, [])
            sets = by_objective.get(objective, {})
            if not sets:
                continue
            lines += ['', *header, *rows[objective]]
            own = [
                _Value(name, objective, m.fit.correction, m.frame)
                for name, m in sets.items()
                if m.fit is not None
            ]
            frame = next(iter(sets.values())).frame
            values = [
                _Value('uncorrected', objective, li.UNCORRECTED, frame),
                *(v for v in rulings if v.objective == objective),
                *own,
            ]
            _judged(sets, values, lines)
            shipped = _shipped_value(own, args.shipped, sets)
            if shipped is None:
                lines.append('\nNo set may stand for the shipped value, so no choice is told.')
            else:
                _choices(sets, shipped, lines)
        if truth is not None:
            for name, m in by_objective['synthetic'].items():
                if 'nothing' in name:
                    check(
                        f'{name}: a field with nothing in it measures nothing', m.fit is None, m.why
                    )
                else:
                    bend = li.judge(truth, m)
                    check(
                        f'{name}: the known lens is measured', bend is not None and bend < 0.1, bend
                    )
        path = out / 'report.md'
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        figure('report', str(path))
    finally:
        session.shutdown()
    return report()


if __name__ == '__main__':
    sys.exit(main())
