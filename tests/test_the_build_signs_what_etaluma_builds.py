"""Every Windows binary Etaluma builds ships signed: the ones the repository commits.

Smart App Control refuses to load an unsigned file the cloud has never
seen, and a binary only Etaluma ships is always one (the Classic's
self-built ``libusb-1.0.dll`` met it on a Windows 11 PC running the signed
beta49). ``scripts/appBuild/config/committed_binaries.py`` finds the Windows
binaries the repository commits into the app, by their header, and
``build.ps1 -SignCommittedBinaries`` signs them for commit.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / 'scripts' / 'appBuild' / 'config'

_spec = importlib.util.spec_from_file_location(
    'committed_binaries', CONFIG / 'committed_binaries.py'
)
committed_binaries = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(committed_binaries)


def _pe(e_lfanew: int = 0x40, signature: bytes = b'PE\0\0') -> bytes:
    """A Windows executable's header: 'MZ', the PE signature's offset at 0x3C, the signature there."""
    header = bytearray(b'MZ' + bytes(0x3A) + e_lfanew.to_bytes(4, 'little'))
    header += bytes(max(0, e_lfanew - len(header)))
    return bytes(header[:e_lfanew]) + signature + bytes(16)


def test_the_finder_lists_every_windows_binary_under_src_by_its_header_and_nothing_else(tmp_path):
    files = {
        'src/pkg/library.dll': _pe(),
        'src/pkg/module.pyd': _pe(),
        'src/pkg/tool.exe': _pe(),
        'src/pkg/no_extension': _pe(),
        'src/pkg/renamed.bin': _pe(e_lfanew=0x80),
        'src/pkg/macos_binary': b'\xcf\xfa\xed\xfe' + bytes(64),
        'src/pkg/linux_binary': b'\x7fELF' + bytes(64),
        'src/pkg/notes.txt': b'MZ is how a Windows binary starts\n',
        'src/pkg/short.dll': b'MZ',
        'src/pkg/mz_without_pe.dll': _pe(signature=b'NE\0\0'),
        'src/pkg/pe_offset_past_the_end.dll': _pe()[:0x40],
        'scripts/outside_src.dll': _pe(),
    }
    for relative, content in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    assert committed_binaries.windows_binaries(str(tmp_path)) == [
        'pkg/library.dll',
        'pkg/module.pyd',
        'pkg/no_extension',
        'pkg/renamed.bin',
        'pkg/tool.exe',
    ]


# Windows binaries committed outside src/, which no signing step reaches,
# each with why it ships unsigned. Etaluma's Micro-Manager device adapter
# ships beside its guide page until Micro-Manager distributes it, unsigned
# until it is signed (Eric, 2026-12-18: "its a test, we will sign it later").
UNSIGNED_FOR_NOW = {
    'docs/guide/micromanager/mmgr_dal_Etaluma.dll': 'Micro-Manager adapter, signed later',
}


def test_every_windows_binary_the_repository_commits_is_where_the_finder_looks():
    # A Windows binary committed outside src/ would reach no signing step;
    # this lists every tracked file whose header is a Windows executable.
    tracked = (
        subprocess.run(['git', 'ls-files', '-z'], cwd=REPO_ROOT, capture_output=True, check=True)
        .stdout.decode()
        .split('\0')
    )
    committed = sorted(
        name
        for name in tracked
        if name
        and os.path.isfile(REPO_ROOT / name)
        and not os.path.islink(REPO_ROOT / name)
        and committed_binaries.is_windows_binary(str(REPO_ROOT / name))
    )

    found = [f'src/{relative}' for relative in committed_binaries.windows_binaries(str(REPO_ROOT))]
    assert committed == sorted(found + list(UNSIGNED_FOR_NOW))
    assert 'src/_lumascope/drivers/libusb_windows/libusb-1.0.dll' in found


def _block(text: str, opener: str) -> str:
    """The top-level block ``opener`` begins, to its closing brace."""
    block = text[text.index(opener) :]
    return block[: block.index('\n}\n')]


def test_sign_committed_binaries_signs_what_the_finder_lists_in_the_clone_and_copies_out_only_signed_files():
    # pin-justified: build.ps1 runs on the Windows build box, not here. The
    # mode lists the binaries with the finder (never a name), signs each in
    # the clone the next run deletes through the one Invoke-Sign, which
    # reads every signature back, passes over one already carrying
    # Etaluma's timestamped signature, and exits before any build.
    build = (REPO_ROOT / 'scripts' / 'appBuild' / 'build.ps1').read_text(encoding='utf-8')

    assert '[switch]$SignCommittedBinaries' in build
    assert 'if ($SignClassicDriver -and $SignCommittedBinaries) {' in build
    assert 'if ($sign_build -or $signing_mode) {' in build
    mode = _block(build, 'if ($SignCommittedBinaries) {\n    Write-Phase')
    assert build.index('git clone --depth 1 --branch $Branch $repo_url $clone') < build.index(mode)
    assert 'Join-Path $clone "scripts\\appBuild\\config\\committed_binaries.py"), $clone' in mode
    assert 'libusb' not in mode
    passed_over = mode.index("$signature.Status -eq 'Valid' -and $signer -eq $publisher_name")
    sign = mode.index('Invoke-Sign $binary')
    copy = mode.index('Copy-Item $binary -Destination $binary_out')
    assert passed_over < sign < copy
    assert 'Join-Path $artifacts "committed_binaries_$build_log_ts"' in mode
    assert mode.rstrip().endswith('Join-Path $binaries_out "sign.log") -Force\n    Exit 0')
