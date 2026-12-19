# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""UF2 images a test builds, in the format the RP2040's bootrom takes
(microsoft/uf2, README, "File format"): a few blocks each, enough for what
`bootloader.judge_image` reads, a chip's family and a MicroPython banner;
and the drive a bootrom serves, a folder the ``mounts`` fixture lists."""

import pathlib
import struct

INFO_RP2040 = 'UF2 Bootloader v3.0\nModel: Raspberry Pi RP2\nBoard-ID: RPI-RP2\n'

RP2040 = 0xE48BFF56
ABSOLUTE = 0xE48BFF57
RP2350 = 0xE48BFF59

_MAGIC0, _MAGIC1, _MAGIC_END = 0x0A324655, 0x9E5D5157, 0x0AB16F30
_PAYLOAD = 256
_FLASH = 0x10000000


def runtime_banner(tag: str) -> bytes:
    """The banner a MicroPython runtime compiles in, for ``tag``."""
    return f'MicroPython {tag} on 2026-08-24; Raspberry Pi Pico with RP2040'.encode()


def uf2(path: pathlib.Path, families=(RP2040, RP2040), text: bytes = b'') -> pathlib.Path:
    """Write a .uf2 of one block per family, ``text`` split across the
    blocks in flash order, so a banner can straddle two blocks."""
    cut = -(-len(text) // len(families)) if text else 0
    blocks = []
    for n, family in enumerate(families):
        payload = text[n * cut : (n + 1) * cut] if text else b''
        header = struct.pack(
            '<8I',
            _MAGIC0,
            _MAGIC1,
            0x2000,
            _FLASH + n * _PAYLOAD,
            _PAYLOAD,
            n,
            len(families),
            family,
        )
        blocks.append(header + payload.ljust(476, b'\0') + struct.pack('<I', _MAGIC_END))
    path.write_bytes(b''.join(blocks))
    return path


def erase_image(path: pathlib.Path) -> pathlib.Path:
    """An erase image's shape: RP2040 and ABSOLUTE blocks, no MicroPython."""
    return uf2(path, (RP2040, ABSOLUTE))


def runtime_image(path: pathlib.Path, tag: str) -> pathlib.Path:
    """A MicroPython runtime for the RP2040 stating ``tag``."""
    return uf2(path, text=runtime_banner(tag))


def bootloader_drive(folder: pathlib.Path, info: str | None = INFO_RP2040) -> pathlib.Path:
    """A bootrom's drive: ``folder``, holding the ``INFO_UF2.TXT`` ``info``."""
    folder.mkdir()
    if info is not None:
        (folder / 'INFO_UF2.TXT').write_text(info)
    return folder
