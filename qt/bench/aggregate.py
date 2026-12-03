# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Turn a benchmark results folder into one table: each figure's median over a condition's runs, with its range.

    python -m qt.bench.aggregate qt/bench/results/<stamp>

Prints the Markdown table and writes ``summary.json`` beside the runs. A
run's figure is the run's own percentile; the table's number is the median
of those across the runs, and ``[low-high]`` their range, so one odd run
shows as a wide range rather than moving the median. A discarded run (taken
under load and run again) is left out.
"""

from __future__ import annotations

import json
import pathlib
import statistics
import sys

from qt.bench.bench import PY_SPY_RATE_HZ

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
    ('Load average 1 min, median in window', ('loadavg_1min', 'p50')),
    ("The GUI's own display fps (median)", ('host_display_fps', 'p50')),
    ('Qt window code (digest)', None),
    ('Window (device px)', None),
    ('Live image (device px)', None),
)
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


def _runs(folder: pathlib.Path) -> dict[str, list[tuple[pathlib.Path, dict]]]:
    runs: dict[str, list[tuple[pathlib.Path, dict]]] = {}
    for path in sorted(folder.glob('*.json')):
        if (
            path.name.endswith('.raw.json')
            or path.name in ('plan.json', 'summary.json')
            or '_discarded' in path.name
        ):
            continue
        figures = json.loads(path.read_text(encoding='utf-8'))
        runs.setdefault(figures['condition'], []).append((path, figures))
    return runs


def _row_cell(label: str, path, runs: list[tuple[pathlib.Path, dict]]) -> tuple[str, list | None]:
    if label == 'Frames heard / shown':
        return ' / '.join(
            _cell([f.get(k) for _, f in runs]) for k in ('frames_heard', 'frames_shown')
        ), None
    if label == 'Threads':
        return _cell([_threads(p.with_suffix('.raw.json')) for p, _ in runs]), None
    if label.startswith('Qt window code'):
        digests = sorted({f['qt_tree']['sha256'] for _, f in runs if f.get('qt_tree')})
        return ', '.join(digests) or '-', None
    if path is None:
        key = 'window_px' if label.startswith('Window') else 'live_image_px'
        sizes = sorted({tuple(f[key]) for _, f in runs if f.get(key)})
        return ', '.join('x'.join(str(v) for v in size) for size in sizes) or '-', None
    values = [_at(f, path) for _, f in runs]
    return _cell(values), values


def _function(frame: str) -> str:
    """A raw frame ``name (file:line)`` as ``name (file)``, so a function's lines count together."""
    name, _, place = frame.partition(' (')
    if not place:
        return frame
    place = place.rstrip(')')
    return f'{name} ({place.rpartition(":")[0] or place})'


def py_spy_summary(path: pathlib.Path, rate_hz: float, seconds: float, top: int = 12) -> dict:
    """What a ``py-spy record --gil --format raw`` file says: the lock's share of wall, by thread and by function.

    Each raw line is one stack, frames joined by ``;`` (the thread first),
    then its sample count. With ``--gil`` a sample is kept only when some
    thread holds the lock, so the samples over ``rate_hz * seconds`` are the
    share of wall time the lock was held, W3c's figure. A function's share
    is inclusive: the samples of every stack it is on.
    """
    threads: dict[str, int] = {}
    functions: dict[str, int] = {}
    total = 0
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        stack, _, count = line.rpartition(' ')
        if not stack or not count.isdigit():
            continue
        samples = int(count)
        total += samples
        frames = stack.split(';')
        threads[frames[0]] = threads.get(frames[0], 0) + samples
        for name in {_function(frame) for frame in frames[1:]}:
            functions[name] = functions.get(name, 0) + samples
    possible = rate_hz * seconds
    return {
        'samples': total,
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
    runs = _runs(folder)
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
            if values is not None:
                summary.setdefault(label, {})[condition] = values
            cells.append(cell)
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    sampled = []
    for condition in order:
        for path, figures in runs[condition]:
            sample = path.with_suffix('.pyspy.txt')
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
    return '\n'.join(lines), summary


def main(argv: list[str]) -> int:
    folder = pathlib.Path(argv[0])
    table, summary = summarize(folder)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(table)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
