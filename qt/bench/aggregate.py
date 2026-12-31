# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Turn a benchmark results folder into one table: each figure's median over a condition's runs, with its range.

    python -m qt.bench.aggregate qt/bench/results/<stamp>

Prints the Markdown table and writes ``summary.json`` beside the runs: each
printed row's per-run values, and the runs named under the table. A run's
figure is the run's own percentile; the table's number is the median of
those across the runs, and ``[low-high]`` their range, so one odd run shows
as a wide range rather than moving the median. A discarded run (taken under
load and run again) is left out, and so is a run that measured nothing (its
figures missing, or written incomplete): each is named under the table, with
the runs ``plan.json`` records as redone or started over the CPU limit and
every sampled run that left no sample.
"""

from __future__ import annotations

import json
import pathlib
import statistics
import sys

from qt.bench.bench import PY_SPY_RATE_HZ
from tools.profiling.aggregate import folded_stacks

# (row label, the path into a run's figures); None for a row worked out apart.
ROWS: tuple[tuple[str, tuple[str, ...] | None], ...] = (
    ('GIL wake-up late p50 (ms)', ('gil_late_ms', 'p50')),
    ('GIL wake-up late p95 (ms)', ('gil_late_ms', 'p95')),
    ('GIL wake-up late p99 (ms)', ('gil_late_ms', 'p99')),
    ('GIL wake-up late max (ms)', ('gil_late_ms', 'max')),
    ('GIL wake-ups late > 2 ms (count in window)', ('gil_late_over_ms', '2')),
    ('GIL wake-ups late > 5 ms (count in window)', ('gil_late_over_ms', '5')),
    ('Camera fps (probe)', ('camera_fps',)),
    ('Displayed fps (new-frame swaps)', ('display_fps',)),
    ('Frames heard / shown', None),
    ('Frame-to-screen p50 (ms)', ('frame_to_screen_ms', 'p50')),
    ('Frame-to-screen p95 (ms)', ('frame_to_screen_ms', 'p95')),
    ('Frame-to-screen p99 (ms)', ('frame_to_screen_ms', 'p99')),
    ('Frame-to-screen max (ms)', ('frame_to_screen_ms', 'max')),
    ('Shown-frame interval p95 (ms)', ('shown_interval_ms', 'p95')),
    ('Input post-to-handler p50 (ms)', ('input_ms', 'p50')),
    ('Input post-to-handler p95 (ms)', ('input_ms', 'p95')),
    ('Input post-to-handler p99 (ms)', ('input_ms', 'p99')),
    ('Input post-to-handler max (ms)', ('input_ms', 'max')),
    ('CPU mean (% of one core)', ('cpu_percent', 'mean')),
    ('RSS median (MB)', ('rss_mb', 'p50')),
    ('Threads', None),
    ('Start: session created (s)', ('marks_s', 'session_created')),
    ('Start: first frame heard (s)', ('marks_s', 'first_frame_heard')),
    ('Start: first frame drawn (s)', ('marks_s', 'first_frame_drawn')),
    ('Start: start finished (s)', ('marks_s', 'start_finished')),
    ('Machine CPU busy, median in window (%)', ('system_cpu_percent', 'p50')),
    ("The GUI's own display fps (median)", ('host_display_fps', 'p50')),
    ('Qt window code (digest)', None),
    ('Window (device px)', None),
    ('Live image (device px)', None),
)
# The two Kivy conditions are in recorded runs only: the committed results and
# those measured from the tag ``last-kivy-window``.
CONDITION_ORDER = ('qt', 'qtsmall', 'qtnoframes', 'kivy30', 'kivymax', 'headless', 'bare')


def _at(figures: dict, path: tuple[str, ...]):
    value = figures
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _number(value: float) -> str:
    return f'{value:.3g}' if abs(value) < 1000 else f'{value:.0f}'


def _cell(values: list) -> str:
    numbers = [v for v in values if isinstance(v, (int, float))]
    if not numbers:
        return '-'
    middle = _number(statistics.median(numbers))
    if len(numbers) == 1:
        return middle
    return f'{middle} [{_number(min(numbers))}-{_number(max(numbers))}]'


def _threads(raw_path: pathlib.Path) -> float | None:
    if not raw_path.exists():
        return None
    samples = json.loads(raw_path.read_text(encoding='utf-8')).get('samples', [])
    return statistics.median(s['threads'] for s in samples) if samples else None


def _runs(
    folder: pathlib.Path,
) -> tuple[dict[str, list[tuple[pathlib.Path, dict]]], dict[str, str]]:
    """The runs that measured, by condition; and each run left out, with why."""
    runs: dict[str, list[tuple[pathlib.Path, dict]]] = {}
    left_out: dict[str, str] = {}
    for path in sorted(folder.glob('*.json')):
        if (
            path.name.endswith('.raw.json')
            or path.name in ('plan.json', 'summary.json')
            or '_discarded' in path.name
        ):
            continue
        figures = json.loads(path.read_text(encoding='utf-8'))
        if figures.get('missing'):
            left_out[path.stem] = 'no figures written'
        elif figures.get('incomplete'):
            left_out[path.stem] = f'incomplete: {figures["incomplete"]}'
        else:
            runs.setdefault(figures['condition'], []).append((path, figures))
    return runs, left_out


def _row_cell(label: str, path, runs: list[tuple[pathlib.Path, dict]]) -> tuple[str, list]:
    """A row's cell for one condition, and the per-run values it was made from."""
    if label == 'Frames heard / shown':
        values = [[f.get('frames_heard'), f.get('frames_shown')] for _, f in runs]
        return ' / '.join(_cell([v[i] for v in values]) for i in (0, 1)), values
    if label == 'Threads':
        values = [_threads(p.with_suffix('.raw.json')) for p, _ in runs]
        return _cell(values), values
    if label.startswith('Qt window code'):
        values = [(f.get('qt_tree') or {}).get('sha256') for _, f in runs]
        return ', '.join(sorted({v for v in values if v})) or '-', values
    if path is None:
        key = 'window_px' if label.startswith('Window') else 'live_image_px'
        values = [f.get(key) for _, f in runs]
        sizes = sorted({tuple(v) for v in values if v})
        return ', '.join('x'.join(str(v) for v in size) for size in sizes) or '-', values
    values = [_at(f, path) for _, f in runs]
    return _cell(values), values


def _plan_notes(folder: pathlib.Path) -> tuple[dict[str, str], list[str]]:
    """From ``plan.json``: each redone run with its first run's state, and each kept run started over the CPU limit."""
    plan = folder / 'plan.json'
    if not plan.exists():
        return {}, []
    redone: dict[str, str] = {}
    over_limit: list[str] = []
    for entry in json.loads(plan.read_text(encoding='utf-8'))['runs']:
        kept = entry['redone'] or entry
        if entry['redone']:
            why = [k for k in ('busy', 'missing') if entry[k]]
            if entry['incomplete']:
                why.append(f'incomplete: {entry["incomplete"]}')
            redone[entry['label']] = ', '.join(why)
        if kept['started_over_limit']:
            over_limit.append(entry['label'])
    return redone, over_limit


def _function(frame: str) -> str:
    """A raw frame ``name (file:line)`` as ``name (file)``, so a function's lines count together."""
    name, _, place = frame.partition(' (')
    if not place:
        return frame
    place = place.rstrip(')')
    return f'{name} ({place.rpartition(":")[0] or place})'


def py_spy_summary(path: pathlib.Path, rate_hz: float, seconds: float, top: int = 12) -> dict:
    """What a ``py-spy record --gil --threads --format raw`` file says: the lock's share of wall, by thread and by function.

    Each raw line is one stack, frames joined by ``;``, its thread first
    (``--threads``: ``thread (<id>)``, with ``: <name>`` when py-spy has the
    name), then its sample count, read by ``tools.profiling``'s one parser.
    With ``--gil`` a sample is kept only when some thread holds the lock, so
    the samples over ``rate_hz * seconds`` are the share of wall time the
    lock was held, W3c's figure. A function's share is inclusive: the
    samples of every stack it is on. Lines the parser could not read are
    counted, ``skipped_lines``.
    """
    threads: dict[str, int] = {}
    functions: dict[str, int] = {}
    total = 0
    stacks, skipped = folded_stacks(path.read_text(encoding='utf-8', errors='replace'))
    for frames, samples in stacks:
        total += samples
        threads[frames[0]] = threads.get(frames[0], 0) + samples
        for name in {_function(frame) for frame in frames[1:]}:
            functions[name] = functions.get(name, 0) + samples
    possible = rate_hz * seconds
    return {
        'samples': total,
        'skipped_lines': skipped,
        'gil_held_pct_of_wall': round(100.0 * total / possible, 1) if possible else None,
        'threads_pct_of_wall': {
            name: round(100.0 * n / possible, 1)
            for name, n in sorted(threads.items(), key=lambda kv: -kv[1])[:top]
        },
        'functions_pct_of_wall': {
            name: round(100.0 * n / possible, 1)
            for name, n in sorted(functions.items(), key=lambda kv: -kv[1])[:top]
        },
    }


def summarize(folder: pathlib.Path) -> tuple[str, dict]:
    runs, left_out = _runs(folder)
    redone, over_limit = _plan_notes(folder)
    order = [c for c in CONDITION_ORDER if c in runs]
    lines = [
        '| Figure | ' + ' | '.join(f'{c} (n={len(runs[c])})' for c in order) + ' |',
        '|' + '---|' * (len(order) + 1),
    ]
    summary: dict = {}
    for label, path in ROWS:
        cells = []
        for condition in order:
            cell, values = _row_cell(label, path, runs[condition])
            summary.setdefault(label, {})[condition] = values
            cells.append(cell)
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    unsampled = {}
    sampled = []
    for condition in order:
        for path, figures in runs[condition]:
            sample = path.with_suffix('.pyspy.txt')
            sampler = figures.get('py_spy')
            if sampler and not sample.exists():
                unsampled[path.stem] = f'py-spy returned {sampler["returncode"]}'
            if sample.exists():
                spread = py_spy_summary(sample, PY_SPY_RATE_HZ, figures['seconds'])
                summary.setdefault('py_spy', {})[path.stem] = spread
                sampled.append(
                    f'- {path.stem}: GIL held {spread["gil_held_pct_of_wall"]} % of wall; '
                    + ', '.join(
                        f'{name} {pct} %'
                        for name, pct in list(spread['functions_pct_of_wall'].items())[:6]
                    )
                )
    if sampled:
        lines += [
            '',
            'py-spy --gil --native (these runs were paused per sample; their latency rows are perturbed):',
            *sampled,
        ]
    for heading, named in (
        ('Left out (measured nothing)', left_out),
        ('Redone (the first run, discarded)', redone),
        ('Started over the CPU limit', dict.fromkeys(over_limit, '')),
        ('Sampled, no sample written', unsampled),
    ):
        summary[heading] = named
        if named:
            lines += [
                '',
                f'{heading}:',
                *(f'- {k}' + (f': {v}' if v else '') for k, v in named.items()),
            ]
    return '\n'.join(lines), summary


def main(argv: list[str]) -> int:
    folder = pathlib.Path(argv[0])
    table, summary = summarize(folder)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(table)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
