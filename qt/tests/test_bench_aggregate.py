# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The bench's table counts only runs that measured, and names every run it left out, redid or doubts.

Over a hand-made results folder, laid out as ``bench.run_one`` and
``bench._run_plan`` write one: run figures by label, and ``plan.json``
built from ``bench.run_state``, the bench's own record of a run.
"""

import json

from qt.bench import aggregate, bench

LIMIT = 50.0


def _figures(**facts) -> dict:
    return {'condition': 'qt', 'returncode': 0, 'seconds': 1.0, 'camera_fps': 30.0, **facts}


def test_a_run_that_measured_nothing_is_left_out_and_every_doubt_is_named(tmp_path):
    runs = {
        'qt_r1': _figures(),
        'qt_r2': _figures(incomplete='no session', camera_fps=0.0),
        'qt_r3': {'condition': 'qt', 'returncode': 1, 'missing': True},
        'qt_r4': _figures(py_spy={'returncode': 1, 'sample': False}),
    }
    for label, figures in runs.items():
        (tmp_path / f'{label}.json').write_text(json.dumps(figures), encoding='utf-8')
    busy = _figures(system_cpu_percent={'p50': LIMIT + 1})
    plan = [
        {
            'label': 'qt_r1',
            **bench.run_state(busy, 1.0, LIMIT),
            'redone': bench.run_state(runs['qt_r1'], LIMIT + 2, LIMIT),
        },
        *(
            {'label': label, **bench.run_state(runs[label], 1.0, LIMIT), 'redone': None}
            for label in ('qt_r2', 'qt_r3', 'qt_r4')
        ),
    ]
    (tmp_path / 'plan.json').write_text(json.dumps({'runs': plan}), encoding='utf-8')

    assert aggregate.main([str(tmp_path)]) == 0
    table, _ = aggregate.summarize(tmp_path)
    summary = json.loads((tmp_path / 'summary.json').read_text(encoding='utf-8'))

    assert '| qt (n=2) |' in table
    assert '| Camera fps (probe) | 30 [30-30] |' in table
    named = {
        'Left out (measured nothing)': {
            'qt_r2': 'incomplete: no session',
            'qt_r3': 'no figures written',
        },
        'Redone (the first run, discarded)': {'qt_r1': 'busy'},
        'Started over the CPU limit': {'qt_r1': ''},
        'Sampled, no sample written': {'qt_r4': 'py-spy returned 1'},
    }
    for heading, runs_named in named.items():
        assert summary[heading] == runs_named
        assert f'{heading}:' in table
        for label in runs_named:
            assert f'- {label}' in table
    printed = [label for label, _ in aggregate.ROWS]
    assert {label: len(summary[label]['qt']) for label in printed} == dict.fromkeys(printed, 2)
