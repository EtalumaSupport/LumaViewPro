"""``--walk`` is read, or refused, before a window opens.

A walk is the list of GUI steps a person performs by hand against the
simulator or a real scope; ``--walk`` lets the session perform the mechanical
ones. The flag is read by ``_lumascope.modules.walk_file.take_walk_flag``,
which the launcher calls before it builds a window; its refusals are run
against that function, so no test here can start the app. The driver itself
is ``qt.walk``, whose tests are in ``qt/tests``.
"""

import json
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
# What Kivy's launcher says its driver needs.
_NEEDS = ('pytest', 'the development requirements: pip install -r requirements-dev.txt')

pytestmark = pytest.mark.skipif(
    sys.platform.startswith('linux') and not __import__('os').environ.get('DISPLAY'),
    reason='needs a display for a real Kivy window',
)


@pytest.mark.parametrize(
    'args, simulate, says',
    [
        (['--walk={inject}'], False, "step 2: 'inject' needs --simulate"),
        (['--walk={walk}', '--walk={walk}'], True, 'give --walk once'),
        (['--walk={bad}'], True, 'unknown action'),
    ],
)
def test_the_flag_is_refused_and_taken_out_of_argv(tmp_path, args, simulate, says):
    from _lumascope.modules.walk_file import WalkFileError, take_walk_flag

    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'press', 'path': 'Panel/btn'}]))
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps([{'do': 'dance'}]))
    inject = tmp_path / 'inject.json'
    inject.write_text(
        json.dumps(
            [
                {'do': 'press', 'path': 'Panel/btn'},
                {'do': 'inject', 'fault': 'unplug', 'args': {'board': 'led'}},
            ]
        )
    )
    argv = [
        'lumaviewpro.py',
        *[a.format(walk=walk, bad=bad, inject=inject) for a in args],
        '--other',
    ]
    with pytest.raises(WalkFileError, match=__import__('re').escape(says)):
        take_walk_flag(argv, simulate=simulate, needs=_NEEDS)
    assert argv == ['lumaviewpro.py', '--other']


def test_the_flag_gives_the_walk_and_leaves_argv_for_kivy(tmp_path):
    from _lumascope.modules.walk_file import take_walk_flag

    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'quit'}]))
    argv = ['lumaviewpro.py', f'--walk={walk}']
    assert take_walk_flag(argv, simulate=True, needs=_NEEDS) == (walk.resolve(), [{'do': 'quit'}])
    assert argv == ['lumaviewpro.py']
    assert take_walk_flag(argv, simulate=True, needs=_NEEDS) is None


def test_a_walk_that_injects_nothing_is_taken_for_a_real_scope(tmp_path):
    from _lumascope.modules.walk_file import take_walk_flag

    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'press', 'path': 'Panel/btn'}, {'do': 'quit'}]))
    argv = ['lumaviewpro.py', f'--walk={walk}']
    assert take_walk_flag(argv, simulate=False, needs=_NEEDS) == (
        walk.resolve(),
        [{'do': 'press', 'path': 'Panel/btn'}, {'do': 'quit'}],
    )
    assert argv == ['lumaviewpro.py']


def test_a_walk_without_the_development_requirements_is_refused_before_kivy(tmp_path):
    # The install scripts' venv holds requirements.txt only, and the driver's
    # touches import pytest through kivy.tests; the child runs as that venv
    # does, with pytest not importable, so the refusal is the flag's, not a
    # traceback from the driver's import after bring-up.
    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'quit'}]))
    r = subprocess.run(
        [
            sys.executable,
            '-c',
            "import sys; sys.modules['pytest'] = None; "
            'from _lumascope.modules.walk_file import WalkFileError, take_walk_flag\n'
            'try:\n'
            f'    argv = ["lumaviewpro.py", "--walk={walk}"]\n'
            f'    take_walk_flag(argv, simulate=True, needs={_NEEDS})\n'
            'except WalkFileError as e:\n'
            '    print(e)',
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == (
        '--walk needs the development requirements: pip install -r requirements-dev.txt'
    ), r.stdout


def test_reading_the_flag_imports_no_kivy():
    # lumaviewpro.py reads the flag before Kivy is imported, so a refusal
    # exits before a window opens.
    r = subprocess.run(
        [
            sys.executable,
            '-c',
            'import sys; import _lumascope.modules.walk_file; '
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'kivy'))",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == '[]', r.stdout


def test_the_walk_file_parser_names_each_defect():
    from _lumascope.modules.walk_file import WalkFileError, parse_walk

    for text, says in [
        ('{}', 'a list of steps'),
        ('[{"do": "press"}]', "step 1: 'press' needs path"),
        ('[{"do": "press", "path": "a", "colour": 1}]', "step 1: unknown key 'colour'"),
        ('[{"do": "choose", "path": "a"}]', "step 1: 'choose' needs file or cancel"),
        ('[{"do": "read", "path": "a", "props": "text"}]', 'props'),
        ('[{"do": "quit"}, {"do": "wait"}]', 'step 1: quit ends a walk'),
        (
            '[{"do": "wait"}, {"do": "keep_startup_notices"}]',
            'step 2: keep_startup_notices says what happens before step 1',
        ),
        ('[{"do": "hold"}]', "step 1: 'hold' needs seconds"),
        ('[{"do": "hold", "seconds": -1}]', 'seconds is a finite number of seconds'),
        ('[{"do": "hold", "seconds": Infinity}]', 'seconds is a finite number of seconds'),
        ('[{"do": "hold", "seconds": true}]', 'seconds is a finite number of seconds'),
        ('[{"do": "wait", "timeout_s": Infinity}]', 'timeout_s is a finite number of seconds'),
        ('[{"do": "press", "path": "a", "settle_s": true}]', 'settle_s is a finite number'),
        ('[{"do": "inject"}]', "step 1: 'inject' needs fault"),
        ('[{"do": "inject", "fault": "nosuch"}]', "unknown fault 'nosuch' (one of answer_model, "),
        # A read, and a member kept off the wire, are not faults a walk injects.
        ('[{"do": "inject", "fault": "injected"}]', "unknown fault 'injected'"),
        (
            '[{"do": "inject", "fault": "exposed_under", "args": {"frame": 1}}]',
            "unknown fault 'exposed_under'",
        ),
        ('[{"do": "inject", "fault": "unplug", "args": ["led"]}]', 'args is an object'),
        (
            '[{"do": "inject", "fault": "remove_camera", "args": {"extra": 1}}]',
            "unknown argument 'extra' for 'remove_camera'",
        ),
        ('[{"do": "inject", "fault": "unplug"}]', "'unplug' needs board"),
        # A shot replaces what is at its name, so a second of the same file
        # would silently take the first one's place.
        (
            '[{"do": "shot", "name": "a"}, {"do": "shot", "name": "figs/../a"}]',
            "step 2: shot 'figs/../a' writes the file step 1 writes",
        ),
        ('[{"do": "shot", "name": "a", "path": 3}]', 'path is text'),
    ]:
        with pytest.raises(WalkFileError, match=__import__('re').escape(says)):
            parse_walk(text, source='w.json')
    with pytest.raises(json.JSONDecodeError):
        parse_walk('not json', source='w.json')
    parse_walk(
        '[{"do": "hold", "seconds": 0.5}, {"do": "inject", "fault": "remove_camera"},'
        ' {"do": "inject", "fault": "unplug", "args": {"board": "led"}}]',
        source='w.json',
    )
