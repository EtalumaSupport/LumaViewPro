# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Profile a running LumaViewPro process: sampled self-time x psutil total CPU
-> a stamped, ranked absolute-per-function CPU artifact.

Out-of-process by construction -- it attaches to the live PID, so it adds no
load to LVP's hot path. Run it on the bench box against a live session:

    python -m tools.profiling.profile_session --pid <LVP_PID> \
        --duration 60 --rate 50 --scenario liveview-fit \
        --settings-json data/current.json

The sampler is austin's on-CPU mode, which counts no waiting thread as CPU. It
attaches without elevation on Windows; on macOS it runs under sudo, against a
LumaViewPro started from a Homebrew Python, since macOS refuses any attach to
python.org's hardened interpreter. austin cannot read a file or function name
that is not plain ASCII: a LumaViewPro run from a folder so named has its own
functions counted under ``<no Python frame>``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
from dataclasses import asdict
from pathlib import Path

import psutil

# This checkout's own API, whatever lumascope.pth the interpreter holds.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from _lumascope.modules.log_stamp import LOG_DATEFMT
from tools.profiling.aggregate import compute_absolute_cpu, parse_folded

# austin is a sampling profiler: a low rate is cheap but coarse, a long window
# recovers the resolution. 50 Hz over 60 s = 3000 votes (~+-2% on a 10% fn).
DEFAULT_RATE_HZ = 50
DEFAULT_DURATION_S = 60


def _repo_root() -> Path:
    # tools/profiling/profile_session.py -> repo root two levels up.
    return Path(__file__).resolve().parents[2]


# The launch banner's lines (_lumascope.lvp_logger.log_environment_banner), by label. The
# banner opens with Version and closes with Git. The round-trip test writes a
# banner with the real function and reads it back here, so a relabelled banner
# fails a test rather than every artifact. One log file holds launches of
# every version it has seen, so a line in the layout LVP wrote before the
# stamp moved to the front of the line is read too, with its own date format.
_BANNER_TAIL = r' - lvp_logger\.py - \[LVP Main  \] (\w+):\s+(.*)$'
_BANNER_LINES = (
    (
        re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) \[\w+\] \[[^\]]*\]' + _BANNER_TAIL),
        LOG_DATEFMT,
    ),
    (
        re.compile(r'^\[\w+\] \[[^\]]*\] (\d\d/\d\d/\d{4} \d\d:\d\d:\d\d\.\d{3})' + _BANNER_TAIL),
        '%m/%d/%Y %H:%M:%S',
    ),
)
_BANNER_FIELDS = {
    'Version': 'version',
    'Built': 'built',
    'CommitGUID': 'commit_guid',
    'BuildID': 'build_id',
    'Runtime': 'runtime',
    'PID': 'pid',
    'Git': 'git',
}
# A banner's time is the logger's local wall time, to the millisecond; the
# process's start is psutil's. Under load the two have disagreed by about a
# second, the banner earlier. The slack only has to keep a recycled PID's banner
# from an earlier process out, so it is a minute, not the clocks' agreement.
_START_SLACK_S = 60.0


def _banners(path: Path) -> list[tuple[float, dict]]:
    """Every complete banner in one log file, oldest first, with its time."""
    banners = []
    current: dict | None = None
    started = 0.0
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        match, datefmt = next(
            ((m, fmt) for pattern, fmt in _BANNER_LINES if (m := pattern.match(line))),
            (None, None),
        )
        if not match or match.group(2) not in _BANNER_FIELDS:
            continue
        stamp, label, value = match.groups()
        if label == 'Version':
            current = {}
            started = time.mktime(time.strptime(stamp[:-4], datefmt))
            started += int(stamp[-3:]) / 1000
        if current is None:
            continue
        current[_BANNER_FIELDS[label]] = value.strip()
        if label == 'Git':
            banners.append((started, current))
            current = None
    return banners


def _build_of(pid: int) -> dict:
    """The build the process names in its own launch banner, or why there is none.

    The profiled process's log is the one it holds open, so the profiler never
    guesses a data folder. Its banner is the newest one naming its PID and
    written after it started: a recycled PID's banner in an old backup is not
    it, and a process that wrote no banner (one that has not yet built a
    session, which is where every host writes it) has none.
    """
    try:
        proc = psutil.Process(pid)
        started = proc.create_time()
        logs = [Path(f.path) for f in proc.open_files() if Path(f.path).name == 'lumaviewpro.log']
    except psutil.Error as e:
        return {'build': None, 'build_identity_source': f'process {pid} not readable: {e}'}
    if len(logs) != 1:
        held = 'no LumaViewPro log' if not logs else f'{len(logs)} LumaViewPro logs'
        return {'build': None, 'build_identity_source': f'{held} open in process {pid}'}
    # The live log and its rotated backups, newest first.
    files = sorted(logs[0].parent.glob('lumaviewpro.*'), key=lambda p: p.stat().st_mtime)
    for path in reversed(files):
        for when, banner in reversed(_banners(path)):
            if banner.get('pid') == str(pid) and when >= started - _START_SLACK_S:
                return {'build': banner, 'build_identity_source': str(path)}
    return {
        'build': None,
        'build_identity_source': f'no banner for process {pid} in {logs[0].parent}',
    }


def describe_build(manifest: dict) -> str:
    """The profiled build in a few words, or why it is not known."""
    build = manifest['build']
    if build is None:
        return f'build unknown: {manifest["build_identity_source"]}'
    return f'{build["version"]} {build["git"]}'


def _config_snapshot(settings_json: Path | None) -> dict:
    # A profile is only comparable to another at the SAME config. Snapshot the
    # knobs that move CPU so a later compare can refuse mismatched runs.
    keys = ('live_view_fps', 'preview_host_downscale')
    snap: dict = {'settings_json': str(settings_json) if settings_json else None}
    if settings_json and settings_json.exists():
        try:
            data = json.loads(settings_json.read_text(encoding='utf-8', errors='replace'))
            for key in keys:
                if key in data:
                    snap[key] = data[key]
        except (json.JSONDecodeError, OSError):
            snap['settings_read_error'] = True
    return snap


def _sample_total_cpu(pid: int, duration_s: float, out: list[float], stop: threading.Event) -> None:
    """Sample the target process's total CPU (all threads, all cores) once per
    second for the window. psutil percent is relative to one core (>100% on
    multiple cores); the first read primes the baseline and is discarded."""
    try:
        proc = psutil.Process(pid)
        proc.cpu_percent(interval=None)  # prime; first value is always 0.0
    except psutil.Error:
        return
    deadline = time.monotonic() + duration_s
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            out.append(proc.cpu_percent(interval=1.0))
        except psutil.Error:
            break


def tool_path(name: str) -> str:
    """Absolute path to a sampling tool's program (austin, mojo2austin, py-spy).

    A bare name fails under ``sudo`` (needed to attach on macOS), whose
    sanitized PATH omits this Python's programs, and in a venv that was not
    activated. So the folder this Python installs programs in comes first, then
    PATH for a tool that lives elsewhere.
    """
    scripts = sysconfig.get_path('scripts')
    found = shutil.which(name, path=scripts) or shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"{name} not found among this Python's programs ({scripts}) or on PATH. "
        f'Install the dev requirements (pip install -r requirements-dev.txt).'
    )


# The one sampler. py-spy counts a sleeping thread as CPU on macOS (ground truth
# 2026-10-09: a sleeper at 0.47 cores); austin's on-CPU mode passes both
# ground-truth checks there and on Windows.
AUSTIN = 'austin -c'


def sampler_command(pid: int, duration_s: int, rate_hz: int, out: Path) -> list[str]:
    """The command that records ``duration_s`` of the process's on-CPU stacks to ``out``."""
    interval_us = round(1_000_000 / rate_hz)
    return [
        tool_path('austin'),
        '-c',
        '-i',
        f'{interval_us}us',
        '-x',
        str(duration_s),
        '-p',
        str(pid),
        '-o',
        str(out),
    ]


# The leaf of an on-CPU sample with no Python frame on its thread's stack, so
# its CPU is counted rather than skipped.
NO_PYTHON_FRAME = '<no Python frame>'


def austin_to_folded(text: str) -> str:
    """Austin's text samples as the folded lines ``parse_folded`` reads.

    ``mojo2austin`` writes one line per sample: ``P<pid>;T<iid>:<tid>;`` then
    frames ``file:qualname:line`` and the sample's microseconds. Each becomes
    one folded sample with its frames written ``qualname (file:line)``. The
    microseconds are dropped: a line is a sample.
    """
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        head = line.rpartition(' ')[0]
        frames = head.split(';')[2:]
        folded = []
        for frame in frames:
            parts = frame.rsplit(':', 2)
            folded.append(f'{parts[1]} ({parts[0]}:{parts[2]})' if len(parts) == 3 else frame)
        lines.append(f'{";".join(folded) or NO_PYTHON_FRAME} 1')
    return '\n'.join(lines) + '\n'


# austin's exits (austin 4.1.0 src/austin.c, error.h): its -x window ends by
# emulating Ctrl-C, so a full recording returns -SIGINT, which macOS and Linux
# report as 254 and Windows as 4294967294. A refused attach is AUSTIN_EPERM, 2.
_AUSTIN_WINDOW_ENDED = (254, 4294967294)
_AUSTIN_EPERM = 2


def _recorded(returncode: int, target_running: bool) -> bool:
    """Whether austin's exit left a recording to read.

    austin exits 0 when it can no longer read its target. A target that exited
    mid-window leaves the recording up to its exit; one still running was not
    read, and its recording is short or empty.
    """
    return returncode in _AUSTIN_WINDOW_ENDED or (returncode == 0 and not target_running)


def _still_running(pid: int) -> bool:
    """Whether the profiled process outlived the sampler; a zombie has exited."""
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _attach_hint(host: str, is_root: bool) -> str:
    """Why an attach was refused, where the sampler's own words cannot say."""
    if host != 'darwin':
        return ''
    if not is_root:
        return ' -- on macOS run the whole command under sudo.'
    return (
        ' -- macOS refuses an attach, even to root, to a Python signed with the hardened'
        " runtime (python.org's installer); start LumaViewPro from a Homebrew Python"
        ' (README, macOS).'
    )


def _run_tool(command: list[str]) -> subprocess.CompletedProcess:
    """Run a sampling tool; its messages are UTF-8 whatever the host's own encoding."""
    return subprocess.run(command, capture_output=True, encoding='utf-8', errors='replace')


def _run_sampler(pid: int, duration_s: int, rate_hz: int, raw_path: Path) -> float:
    """Record the process's stacks and leave them at ``raw_path`` as folded lines.

    Returns the seconds the sampler ran: the window asked for, or less when
    the process exited inside it, whose recording up to the exit is kept.
    """
    recorded = raw_path.with_suffix('.mojo')
    started = time.monotonic()
    result = _run_tool(sampler_command(pid, duration_s, rate_hz, recorded))
    recorded_s = time.monotonic() - started
    if not _recorded(result.returncode, _still_running(pid)):
        # Surface the sampler's own reason (permission, dead pid, non-Python
        # target) instead of a bare CalledProcessError -- the failure must be
        # legible.
        hint = ''
        if result.returncode == _AUSTIN_EPERM:
            hint = _attach_hint(sys.platform, hasattr(os, 'geteuid') and os.geteuid() == 0)
        elif result.returncode == 0:
            hint = f' -- it stopped reading process {pid}, which is still running.'
        raise RuntimeError(
            f'{AUSTIN} failed (exit {result.returncode}): {result.stderr.strip()}{hint}'
        )
    text_path = raw_path.with_suffix('.austin')
    converted = _run_tool([tool_path('mojo2austin'), str(recorded), str(text_path)])
    if converted.returncode != 0:
        raise RuntimeError(
            f'mojo2austin failed (exit {converted.returncode}): {converted.stderr.strip()}'
        )
    raw_path.write_text(
        austin_to_folded(text_path.read_text(encoding='utf-8', errors='replace')),
        encoding='utf-8',
    )
    return recorded_s


def profile(
    pid: int,
    duration_s: int,
    rate_hz: int,
    scenario: str,
    outdir: Path,
    settings_json: Path | None,
) -> Path:
    """Run one profiling capture and write the artifact. Returns its path."""
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    build = _build_of(pid)
    raw_path = outdir / f'stacks_{stamp}.folded'

    cpu_samples: list[float] = []
    stop = threading.Event()
    cpu_thread = threading.Thread(
        target=_sample_total_cpu, args=(pid, duration_s, cpu_samples, stop), daemon=True
    )
    cpu_thread.start()
    recorded_s = _run_sampler(pid, duration_s, rate_hz, raw_path)
    target_exited = not _still_running(pid)
    stop.set()
    cpu_thread.join(timeout=3)

    folded = raw_path.read_text(encoding='utf-8', errors='replace')
    self_counts, total_samples, skipped = parse_folded(folded)
    mean_pct = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0
    total_cores = mean_pct / 100.0
    functions = compute_absolute_cpu(self_counts, total_samples, total_cores)

    try:
        cmdline = ' '.join(psutil.Process(pid).cmdline())
    except psutil.Error:
        cmdline = 'unknown'

    artifact = {
        'manifest': {
            'timestamp': stamp,
            'machine': platform.node(),
            'os': platform.platform(),
            'scenario': scenario,
            **build,
            'sampler': AUSTIN,
            'pid': pid,
            'cmdline': cmdline,
            # The window asked for; recorded_s is how long the sampler ran,
            # shorter when the process exited inside the window.
            'duration_s': duration_s,
            'recorded_s': round(recorded_s, 1),
            'target_exited': target_exited,
            'rate_hz': rate_hz,
            'total_samples': total_samples,
            'skipped_lines': skipped,
            'total_process_cpu_pct': mean_pct,
            'total_process_cpu_cores': total_cores,
            'cpu_samples_pct': cpu_samples,
            'config': _config_snapshot(settings_json),
        },
        'functions': [asdict(f) for f in functions],
    }
    artifact_path = outdir / f'profile_{scenario}_{stamp}.json'
    artifact_path.write_text(json.dumps(artifact, indent=2), encoding='utf-8')
    _print_ranked(artifact)
    return artifact_path


def _print_ranked(artifact: dict, top_n: int = 20) -> None:
    m = artifact['manifest']
    print(
        f'\nProfile: {m["scenario"]} | {describe_build(m)} | {m["machine"]} | {m["sampler"]}\n'
        f'  {m["total_samples"]} samples @ {m["rate_hz"]} Hz over {m["recorded_s"]}s | '
        f'process CPU {m["total_process_cpu_pct"]:.0f}% ({m["total_process_cpu_cores"]:.2f} cores)'
    )
    if m['target_exited']:
        print(
            f'  The process exited inside the {m["duration_s"]}s window; '
            f'the recording runs to its exit.'
        )
    if m['skipped_lines']:
        print(f'  WARNING: {m["skipped_lines"]} folded lines skipped (format drift?)')
    print(f'\n  {"self CPU%":>9}  {"ms/s":>7}  {"+-95%":>6}  function')
    for fn in artifact['functions'][:top_n]:
        print(
            f'  {fn["cpu_cores"] * 100:8.1f}%  {fn["cpu_ms_per_s"]:7.1f}  '
            f'{fn["err_cores_95"] * 100:5.1f}%  {fn["function"]}'
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Absolute per-function CPU profile of a live LVP.')
    parser.add_argument('--pid', type=int, required=True, help='PID of the running LumaViewPro')
    parser.add_argument(
        '--duration', type=int, default=DEFAULT_DURATION_S, help='seconds to sample'
    )
    parser.add_argument('--rate', type=int, default=DEFAULT_RATE_HZ, help='samples/sec')
    parser.add_argument('--scenario', required=True, help='label, e.g. liveview-fit (for compare)')
    parser.add_argument(
        '--settings-json',
        type=Path,
        default=None,
        help='LVP current.json/settings.json to snapshot',
    )
    parser.add_argument('--outdir', type=Path, default=Path('logs/cpu_profile'))
    args = parser.parse_args(argv)
    profile(args.pid, args.duration, args.rate, args.scenario, args.outdir, args.settings_json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
