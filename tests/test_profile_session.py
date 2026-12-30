# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Tests for the profiling harness (tools/profiling/profile_session.py).

A bare tool name fails under sudo (needed to attach on macOS), which sanitizes
PATH, and in a venv that was not activated. The harness resolves the tool's
absolute path from the folder this Python installs programs in, so the same
command works in both.

The build an artifact names is the profiled process's, read from its own launch
banner in the log it holds open, never the profiler's checkout.
"""

import contextlib
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

from tests.bench_results import launched_from, linked_checkout
from tools.profiling import profile_session
from tools.profiling.aggregate import parse_folded
from tools.profiling.profile_session import (
    AUSTIN,
    NO_PYTHON_FRAME,
    _attach_hint,
    _recorded,
    austin_to_folded,
    sampler_command,
    tool_path,
)


class TestToolPath:
    def test_resolves_in_the_folder_this_python_installs_programs_in(self, tmp_path, monkeypatch):
        # Found with PATH empty (the sudo case, a venv not activated), and where
        # that folder is not the interpreter's own (Windows' Scripts).
        program = tmp_path / 'lvp-made-up-tool'
        program.write_text('')
        program.chmod(0o755)
        monkeypatch.setenv('PATH', '')
        monkeypatch.setattr('sysconfig.get_path', lambda name: {'scripts': str(tmp_path)}[name])
        assert tool_path('lvp-made-up-tool') == str(program)

    def test_falls_back_to_path(self, tmp_path, monkeypatch):
        program = tmp_path / 'lvp-made-up-tool'
        program.write_text('')
        program.chmod(0o755)
        monkeypatch.setenv('PATH', str(tmp_path))
        assert tool_path('lvp-made-up-tool') == str(program)

    def test_raises_when_missing_everywhere(self):
        with pytest.raises(FileNotFoundError, match='lvp-made-up-tool not found'):
            tool_path('lvp-made-up-tool')


# --- the build the profiler names is the profiled process's own --------------

REPO = pathlib.Path(__file__).resolve().parents[1]

# A child LumaViewPro process: it starts the real lvp_logger from a folder of
# links, so its log is that folder's (as the simulator recipe's launch is), then
# does what its mode says and waits, holding the log open, until stdin closes.
_CHILD = """
import sys
import _lumascope.lvp_logger
_lumascope.lvp_logger.start_program_logging()
mode = sys.argv[2]
if mode in ('banner', 'rotated'):
    _lumascope.lvp_logger.log_environment_banner(sys.argv[1], _lumascope.lvp_logger.version, [], [])
if mode == 'rotated':
    _lumascope.lvp_logger.file_handler.doRollover()
print('ready', flush=True)
sys.stdin.readline()
"""


@contextlib.contextmanager
def _lumaviewpro(folder, mode):
    child = subprocess.Popen(
        [sys.executable, '-c', _CHILD, str(folder), mode],
        cwd=str(folder),
        env=launched_from(folder),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == 'ready'
        yield child.pid
    finally:
        child.stdin.close()
        child.wait(timeout=30)


def _main_log(folder):
    return folder / 'logs' / 'LVP_Log' / 'lumaviewpro.log'


def _evidence(pid, folder):
    """What the profiler had to go on, read while the process lives, for a miss's message.

    These tests failed once in a push suite (both on one xdist worker) and in
    no run since, alone or under load; a miss names the process's start, every
    banner line on disk and what the profiler parsed from it.
    """
    import psutil

    lines = [f'process {pid} started {psutil.Process(pid).create_time():.3f}']
    for path in sorted(_main_log(folder).parent.glob('lumaviewpro*')):
        lines.append(f'{path.name}: {path.stat().st_size} bytes')
        lines.append(
            f'  parsed: {[(when, b.get("pid")) for when, b in profile_session._banners(path)]}'
        )
        text = path.read_text(errors='replace').splitlines()
        lines += [f'  {line}' for line in text if '[LVP Main  ]' in line][:10]
    return '\n'.join(lines)


def _foreign_banner(pid, when):
    """Another process's banner, in the layout LVP writes."""
    stamp = time.strftime('%Y-%m-%d %H:%M:%S.000', time.localtime(when))
    lines = [('Version', 'other'), ('PID', str(pid)), ('Git', 'other')]
    return ''.join(
        f'{stamp} [INFO] [MainThread] - lvp_logger.py - [LVP Main  ] {label}: {value}\n'
        for label, value in lines
    )


def _banner_before_the_stamp_moved(pid, when):
    """A banner in the layout LVP wrote before every line began with its stamp."""
    stamp = time.strftime('%m/%d/%Y %H:%M:%S.000', time.localtime(when))
    lines = [('Version', 'older'), ('PID', str(pid)), ('Git', 'older')]
    return ''.join(
        f'[INFO] [MainThread] {stamp} - lvp_logger.py - [LVP Main  ] {label}: {value}\n'
        for label, value in lines
    )


def test_a_log_holding_launches_in_both_layouts_reads_whole(tmp_path):
    older, newer = 1_700_000_000, 1_700_003_600
    log = tmp_path / 'lumaviewpro.log'
    log.write_text(_banner_before_the_stamp_moved(11, older) + _foreign_banner(22, newer))

    found = profile_session._banners(log)

    assert [(when, banner['pid']) for when, banner in found] == [(older, '11'), (newer, '22')]


@pytest.mark.slow
def test_a_profile_names_the_build_its_process_launched_with(tmp_path, monkeypatch):
    folder = linked_checkout(tmp_path)
    monkeypatch.setattr(
        'tools.profiling.profile_session._run_sampler',
        lambda pid, duration_s, rate_hz, raw_path: raw_path.write_text('') or 1.0,
    )

    with _lumaviewpro(folder, 'banner') as pid:
        artifact = json.loads(
            profile_session.profile(pid, 1, 50, 'probe', tmp_path / 'out', None).read_text()
        )
        evidence = _evidence(pid, folder)

    assert artifact['manifest']['sampler'] == AUSTIN
    build = artifact['manifest']['build']
    assert build is not None, f'{artifact["manifest"]["build_identity_source"]}\n{evidence}'
    assert set(build) == {'version', 'built', 'commit_guid', 'build_id', 'runtime', 'pid', 'git'}
    assert build['pid'] == str(pid)
    assert build['version'] == (REPO / 'version.txt').read_text().splitlines()[0].strip()
    assert artifact['manifest']['build_identity_source'] == str(_main_log(folder).resolve())


def test_a_banner_rotated_into_a_backup_is_found_there(tmp_path):
    folder = linked_checkout(tmp_path)

    with _lumaviewpro(folder, 'rotated') as pid:
        found = profile_session._build_of(pid)
        evidence = _evidence(pid, folder)

    assert found['build'] is not None, f'{found["build_identity_source"]}\n{evidence}'
    assert found['build']['pid'] == str(pid)
    assert pathlib.Path(found['build_identity_source']).name == 'lumaviewpro.1.log'


def test_a_process_that_wrote_no_banner_has_none_though_another_did(tmp_path):
    folder = linked_checkout(tmp_path)

    with _lumaviewpro(folder, 'headless') as pid:
        with _main_log(folder).open('a') as log:
            log.write(_foreign_banner(1, time.time()))
        found = profile_session._build_of(pid)

    assert found['build'] is None
    assert found['build_identity_source'].startswith(f'no banner for process {pid}')


def test_a_banner_older_than_the_process_is_not_its_own(tmp_path):
    folder = linked_checkout(tmp_path)

    with _lumaviewpro(folder, 'headless') as pid:
        with _main_log(folder).open('a') as log:
            log.write(_foreign_banner(pid, time.time() - 3600))
        found = profile_session._build_of(pid)

    assert found['build'] is None


def test_a_process_holding_no_log_says_so():
    with subprocess.Popen(
        [sys.executable, '-c', 'import sys; print("ready", flush=True); sys.stdin.readline()'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        child.stdout.readline()
        found = profile_session._build_of(child.pid)
        child.stdin.close()

    assert found == {
        'build': None,
        'build_identity_source': f'no LumaViewPro log open in process {child.pid}',
    }


# --- the sampler ---------------------------------------------------------------


def test_austin_records_on_cpu_stacks_at_the_requested_rate(monkeypatch):
    monkeypatch.setattr('tools.profiling.profile_session.tool_path', lambda name: name)

    command = sampler_command(123, 15, 50, pathlib.Path('/out/stacks.mojo'))

    assert command == [
        'austin',
        '-c',
        '-i',
        '20000us',
        '-x',
        '15',
        '-p',
        '123',
        '-o',
        '/out/stacks.mojo',
    ]


def test_austin_samples_become_one_folded_sample_each():
    # mojo2austin's text: one line per sample, frames file:qualname:line, the
    # sample's microseconds last; a sample on a thread with no Python frame too.
    austin_text = (
        '# austin: 4.0.0\n'
        '# mode: cpu\n'
        'P7;T0:84;<frozen runpy>:_run_module_as_main:199;/w/_synthetic_workload.py:_hot_a:67 24987\n'
        'P7;T0:61;/py/threading.py:Thread._bootstrap:1032;/py/threading.py:Thread.run:1012 20011\n'
        'P7;T0:61 19870\n'
    )

    folded = austin_to_folded(austin_text)
    self_counts, total, skipped = parse_folded(folded)

    assert folded.splitlines()[0] == (
        '_run_module_as_main (<frozen runpy>:199);_hot_a (/w/_synthetic_workload.py:67) 1'
    )
    assert self_counts == {
        '_hot_a (/w/_synthetic_workload.py:67)': 1,
        'Thread.run (/py/threading.py:1012)': 1,
        NO_PYTHON_FRAME: 1,
    }
    assert (total, skipped) == (3, 0)


def test_a_refused_attach_on_the_mac_names_its_cause_by_whether_it_ran_as_root():
    assert 'sudo' in _attach_hint('darwin', is_root=False)
    as_root = _attach_hint('darwin', is_root=True)
    assert 'hardened' in as_root and 'Homebrew' in as_root
    assert _attach_hint('win32', is_root=False) == ''


def test_austin_ending_its_window_or_its_target_is_a_recording_and_nothing_else_is():
    # austin ends its -x window by emulating Ctrl-C and exits -SIGINT, 254 on
    # macOS and 4294967294 on Windows; 0 is a target it can no longer read.
    assert _recorded(254, target_running=True)
    assert _recorded(4294967294, target_running=True)
    assert _recorded(0, target_running=False)
    assert not _recorded(0, target_running=True)
    assert not _recorded(1, target_running=True)
    assert not _recorded(2, target_running=True)


# Prints the length of what a tool said, read as the profiler reads it; the tool
# says one character that ASCII does not hold.
_READS_A_MESSAGE = """
import sys
from tools.profiling.profile_session import _run_tool
said = _run_tool([sys.executable, '-c', 'import sys; sys.stderr.buffer.write(bytes([0xCE, 0xBC]))'])
print(len(said.stderr), hex(ord(said.stderr)))
"""


def test_a_samplers_message_is_read_as_utf_8_on_a_host_whose_encoding_is_not():
    environment = {
        **os.environ,
        'PYTHONUTF8': '0',
        'PYTHONCOERCECLOCALE': '0',
        'LC_ALL': 'C',
    }
    done = subprocess.run(
        [sys.executable, '-c', _READS_A_MESSAGE],
        cwd=REPO,
        env=environment,
        capture_output=True,
        encoding='utf-8',
    )

    assert done.stdout.split() == ['1', '0x3bc'], done.stderr


def test_a_sampler_that_stops_reading_a_live_process_fails_and_says_so(tmp_path, monkeypatch):
    # a stand-in by design: austin needs root to attach on macOS; this one ends
    # as austin does when it cannot read its target, exit 0 and nothing recorded.
    monkeypatch.setattr(
        'tools.profiling.profile_session.subprocess.run',
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, '', ''),
    )
    monkeypatch.setattr('tools.profiling.profile_session.tool_path', lambda name: name)

    with pytest.raises(RuntimeError, match=f'stopped reading process {os.getpid()}'):
        profile_session.profile(os.getpid(), 1, 50, 'unread', tmp_path, None)


@pytest.mark.slow
def test_a_process_that_exits_inside_the_window_keeps_its_recording_and_says_so(
    tmp_path, monkeypatch, capsys
):
    """A profiled process that exits before the window ends leaves the stacks
    recorded up to its exit: the artifact is written, states how long the
    sampler ran rather than the window asked for, and says the process exited."""
    target = subprocess.Popen(
        [sys.executable, '-c', 'import sys; print("ready", flush=True); sys.stdin.readline()'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    target.stdout.readline()
    sample = 'P7;T0:84;/w/app.py:work:12 24987\n'

    # a stand-in by design: austin needs root to attach on macOS and is not run
    # in the suite; this one does what austin 4.0.0 does when its target exits
    # mid-window -- the samples so far in its output, exit 0.
    def sampler_run(command, **kwargs):
        if pathlib.Path(command[0]).name == 'mojo2austin':
            pathlib.Path(command[2]).write_text(
                f'# austin: 4.0.0\n# mode: cpu\n{sample}', encoding='utf-8'
            )
        else:
            target.stdin.close()
            target.wait(timeout=30)
            pathlib.Path(command[command.index('-o') + 1]).write_bytes(b'mojo')
        return subprocess.CompletedProcess(command, 0, '', '')

    monkeypatch.setattr('tools.profiling.profile_session.tool_path', lambda name: name)
    monkeypatch.setattr('tools.profiling.profile_session.subprocess.run', sampler_run)

    path = profile_session.profile(target.pid, 60, 50, 'early', tmp_path / 'out', None)

    manifest = json.loads(path.read_text())['manifest']
    assert manifest['total_samples'] == 1, 'the recording up to the exit is kept'
    assert manifest['target_exited'] is True
    assert manifest['duration_s'] == 60
    assert manifest['recorded_s'] < 60, 'the length recorded, not the window asked for'
    assert 'exited inside the 60s window' in capsys.readouterr().out
