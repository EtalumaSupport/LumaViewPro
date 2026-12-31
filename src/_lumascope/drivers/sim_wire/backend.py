# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The simulated serial backend: the boards a simulated scope has, at the wire.

Handed to a board driver in place of pyserial, it answers discovery with
the simulated scope's boards and opens an `EmulatedPort` to each. The
boards themselves (`EmulatedBoard`, the real firmware running) belong to
the backend and outlive every port opened to them, as a powered board
outlives its USB connection. The driver above it is the production
driver, unchanged; only the hardware is simulated.

Which boards the scope has, and which axes, is decided by the caller from
the scope model and passed in. A scope with no motor axes has no motor
board at all, so this backend offers none and a driver looking for one
finds nothing, as on a manual scope; a scope whose LEDs are not on an LED
board of their own has no LED board here either.
"""

import copy
import json
import pathlib
import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NoReturn

from serial.serialutil import SerialException
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.exceptions import BoardPortFailedError
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID, EL0940_MOTOR_USB_ID
from _lumascope.drivers.sim_wire.mp import ad7173
from _lumascope.drivers.sim_wire.mp.fans import FAN_FAULTS, FANS
from _lumascope.drivers.sim_wire.mp.tmc5072 import AXES, CHIP_FAULTS, CHIPS, FAULTS
from _lumascope.drivers.sim_wire.port import BoardImage, EmulatedBoard, EmulatedPort
from _lumascope.drivers.unit_file import migrated, unit_file_bytes
from _lumascope.lib.build_files import build_root

_PACKAGE = pathlib.Path(__file__).resolve().parent

MOTOR_VID, MOTOR_PID = EL0940_MOTOR_USB_ID
MOTOR_DEVICE = 'simwire:motor'
LED_VID, LED_PID = EL0940_LED_USB_ID
LED_DEVICE = 'simwire:led'

TIMINGS = ('instant', 'realistic')

# The clock the TMC5072s run at, which sets the ramp's velocity and
# acceleration units. At this clock, with the field INI's registers, the
# model reproduces the Stage 0 bench moves to within the API's own poll
# overhead (X 96 mm: 2735 ms modelled, 2947 ms by API wait with a 220 ms
# poll plateau). A fit from the shipped INI's steeper acceleration landed
# at 14.5 MHz and was wrong for that reason.
FCLK_HZ = 16_000_000

# Where each axis physically sits when the simulated board powers up, in
# microsteps from its reference flag's edge: mid-travel, off the flag, so a
# home finds the flag by moving as a real stage does.
START_USTEPS = {'X': 600_000, 'Y': 400_000, 'Z': 600_000, 'T': 150_000}

# Where each axis's far switch sits, in mm from its reference flag's edge:
# the switch-to-switch span an LS850T's X and Y measured at the bench
# (Firmware docs/reference/bench/el0940/2026-11-11_far_end_positions.md: the
# far switch at 119.73 / 79.62 mm in the API frame, whose zero the home sets
# 0.25 mm off the reference switch). A board's stated travel is not where its
# switch is, so the switch is the simulator's own figure; Z has none.
FAR_SWITCH_MM = {'X': 119.98, 'Y': 79.87}

# Which chip sits behind which chip-select pin on each board, as its firmware
# drives them: the motor firmware's XY_chip = Pin(1) and ZT_chip = Pin(5),
# the LED firmware's chip = Pin(1) in front of its DAC, and LED Controller
# 3.0.7's adc_cs = Pin(9) in front of its AD7173-8, which the field firmware
# never selects.
MOTOR_CHIP_SELECT = ((1, 'XY'), (5, 'ZT'))
# The LED board's ADC, by the name the board's model knows it by: the
# target of its faults.
LED_ADC = 'ADC'
LED_CHIP_SELECT = ((1, 'DAC'), (9, LED_ADC))

# The LED board's enable switch in front of each DAC channel, in channel
# order: the LED firmware's enable_pins, of which the field firmware drives
# the first six and a 5.0 firmware all eight.
LED_ENABLE_PINS = (14, 15, 18, 19, 20, 21, 23, 24)

# A complete unit config from the board bring-up template, built by the
# Firmware repo's tools/build_firmware_mpy.py. The firmware reads all of it
# at boot; the simulator sets the model and the axes.
_MOTORCONFIG_BASE = _PACKAGE / 'firmware' / 'motorconfig-base.json'


def _runtime_tags() -> dict[str, str]:
    """Firmware dialect -> the MicroPython tag its boards run, for every
    runtime the simulator has. The pin file is the one place this lives; the
    runtime build reads it too."""
    tags = {}
    for line in (_PACKAGE / 'runtime' / 'MICROPYTHON_PIN').read_text().splitlines():
        fields = line.split()
        if fields and not fields[0].startswith('#'):
            tags[fields[0]] = fields[1]
    return tags


RUNTIME_TAGS = _runtime_tags()
# The motor firmwares a simulated motor board can run: the pinned dialects
# whose motor image the simulator holds. A runtime is pinned before the first
# firmware built for it has a motor image, so a pin row alone is not one.
DIALECTS = tuple(
    dialect for dialect in RUNTIME_TAGS if (_PACKAGE / 'firmware' / f'motor-{dialect}.mpy').exists()
)
# The firmware a simulated scope's board runs unless a caller names another:
# the one the shipped boards run.
DEFAULT_DIALECT = 'field'
# The 5.0 firmware tree, whose motor build a simulated motor board can run
# too. It is no member of DIALECTS: its image is a folder of modules with a
# unit file of its own, and it speaks another language than theirs.
EL0940_DIALECT = '5.0'
# The fans a simulated 5.0 unit's file states, its `Fan` as the board reads
# it: both of the EL-0940-04 and -05 board's circuits, the on/off fan and the
# PWM fan starting at full speed, so both are driven in the simulator. The
# shipped units' on/off fan alone, and no fan, are a test's `MotorBoardSpec.fan`.
EL0940_FAN = (('HiLo', 'fitted'), ('PWM', 100))


def runtime_platform() -> str | None:
    """The runtime directory this machine's MicroPython builds live in, or
    None where no runtime is built for it. The platforms are the ones the
    runtime build script produces; a machine outside them can still run
    the fast tier, so this answers rather than raises."""
    if sys.platform == 'darwin':
        return 'darwin'
    if sys.platform.startswith('linux') and platform.machine() == 'x86_64':
        return 'linux-x86_64'
    return None


def runtime_path(dialect: str) -> pathlib.Path:
    """The MicroPython runtime a dialect runs on, for this machine, or a
    refusal naming why."""
    return _runtime_at(RUNTIME_TAGS[dialect])


def _runtime_at(tag: str) -> pathlib.Path:
    """This machine's MicroPython runtime at a tag, or a refusal naming why."""
    platform_tag = runtime_platform()
    if platform_tag is None:
        raise SerialException(
            f'no simulator runtime for {sys.platform}/{platform.machine()}; '
            'the firmware-backed simulator runs on macOS and Linux x86_64'
        )
    path = _PACKAGE / 'runtime' / platform_tag / f'micropython-{tag}'
    if not path.exists():
        raise SerialException(
            f'{path} missing: run src/_lumascope/drivers/sim_wire/runtime/build_sim_runtime.sh'
        )
    return path


def runtime_missing(dialect: str) -> str | None:
    """Why this machine cannot run a dialect's runtime, or None when it
    can. The Linux runtime is built where it runs rather than committed,
    so a supported platform can still be without one."""
    try:
        runtime_path(dialect)
    except SerialException as ex:
        return str(ex)
    return None


def _register_table_dir(dialect: str) -> pathlib.Path:
    """Where a dialect's boards' register tables are: a 3.0 board has the
    ones LumaViewPro ships; a field board has its own, because the field
    parser reads the comments in the current ones as registers and fails."""
    if dialect == 'field':
        return _PACKAGE / 'firmware' / 'field-ini'
    return build_root() / 'data' / 'firmware'


def register_tables(dialect: str) -> frozenset[str]:
    """The register tables a dialect's simulated board can boot, by file name:
    a unit config's ``IniFiles`` must name only these."""
    return frozenset(path.name for path in _register_table_dir(dialect).glob('*.ini'))


def _refuse_no_firmware_off_the_field_runtime(firmware: str, runs_firmware: bool) -> None:
    """Refuse a board with its firmware off on any runtime but the field one:
    every bare board on record ran the field runtime (1.19.1), and no other
    is guessed at.

    Raises:
        ValueError: ``runs_firmware`` False with ``firmware`` not the field one.
    """
    if not runs_firmware and firmware != DEFAULT_DIALECT:
        raise ValueError(
            f'a board runs no firmware on the {DEFAULT_DIALECT} runtime alone, not {firmware!r}'
        )


def _firmware(
    board: str, firmware: str, build: str | None, runs_firmware: bool
) -> tuple[str, dict[str, bytes], str]:
    """A board's firmware as the simulator holds it: (the runtime its board
    runs, its files by name, what a label calls it).

    A 5.0 firmware is one build of its tree, the folder ``build`` names; any
    other is the one compiled file of that board and firmware, and has no
    build. A board whose firmware does not run, as a new board, a cut
    install or a lost ``main.py`` is, has the runtime and no firmware file,
    and its label says none runs.
    """
    if not runs_firmware:
        return str(runtime_path(firmware)), {}, 'none'
    if firmware != EL0940_DIALECT:
        image = _PACKAGE / 'firmware' / f'{board}-{firmware}.mpy'
        return str(runtime_path(firmware)), {'main.mpy': image.read_bytes()}, firmware
    package = firmware_packages.read_package(build)
    # The build's own manifest names the MicroPython its files were
    # compiled for, which is the one its board runs.
    return (
        str(_runtime_at(package.micropython)),
        dict(package.files),
        f'{firmware} {build} build {package.build}',
    )


def module_path(timing: str) -> tuple[str, ...]:
    """Where a board's firmware finds the simulated hardware modules, which
    shadow the runtime's own, with the timing's clock shadowing `time` ahead
    of them: in instant timing a clock that never waits, in realistic timing
    the runtime's clock once the power-on boot is over."""
    return (str(_PACKAGE / 'mp' / timing), str(_PACKAGE / 'mp'))


@dataclass(frozen=True)
class MotorBoardSpec:
    """The simulated motor board: which scope, which axes, which firmware,
    which clock."""

    model: str
    axes: frozenset[str]
    dialect: str = DEFAULT_DIALECT
    timing: str = 'instant'
    # Whether the board reports every register write (`EmulatedPort.take_writes`).
    # Off unless a test reads them: nothing else does, and unread writes fill
    # the port's bounded store.
    oracle: bool = False
    fclk_hz: float = FCLK_HZ
    start_usteps: tuple[tuple[str, int], ...] = tuple(START_USTEPS.items())
    far_switch_mm: tuple[tuple[str, float], ...] = tuple(FAR_SWITCH_MM.items())
    # A 5.0 unit's fans, as its file's `Fan` states them; None is
    # `EL0940_FAN`, and the unit's own for a `unit_config`.
    fan: tuple[tuple[str, str | int], ...] | None = None
    # A real unit's own motorconfig.json, as its CONFIG command answers it,
    # given through `for_unit`, which takes the model and axes from it. None
    # boots the bring-up template with the model and axes set on it; a
    # unit's config is booted exactly as it is, so a simulated board has that
    # unit's name, axes, scale, offsets and turret positions. The register
    # tables it names still come from the dialect's own set
    # (`register_tables`), so a table the set lacks fails the image build by
    # name.
    unit_config: dict | None = None
    # Whether the firmware runs. False is the board at its MicroPython with
    # its own files and no firmware file, on the field runtime alone.
    runs_firmware: bool = True

    @classmethod
    def for_unit(cls, unit_config: Mapping, **spec) -> 'MotorBoardSpec':
        """The board of the unit whose motorconfig.json is ``unit_config``: its
        model is the config's ``Microscope`` and its axes the ones the config's
        ``Axis Present`` marks, so the config is the one statement of both."""
        config = copy.deepcopy(dict(unit_config))
        axes = frozenset(axis for axis, present in config['Axis Present'].items() if present)
        return cls(config['Microscope'], axes, unit_config=config, **spec)

    def __post_init__(self):
        # A 5.0 board waiting for its unit's file states none; no field board
        # is made without one.
        if not self.axes and self.dialect != EL0940_DIALECT:
            raise ValueError(f'{self.model}: a {self.dialect} motor board has an axis at least')
        unknown = set(self.axes) - set(AXES)
        if unknown:
            raise ValueError(f'{self.model}: unknown axes {sorted(unknown)}')
        if self.dialect not in (*DIALECTS, EL0940_DIALECT):
            raise ValueError(
                f'firmware dialect {self.dialect!r} is not one of {(*DIALECTS, EL0940_DIALECT)}'
            )
        _refuse_no_firmware_off_the_field_runtime(self.dialect, self.runs_firmware)
        if self.timing not in TIMINGS:
            raise ValueError(f'timing mode {self.timing!r} is not one of {TIMINGS}')
        if self.unit_config is not None:
            unit_model = self.unit_config['Microscope']
            unit_axes = {
                axis for axis, present in self.unit_config['Axis Present'].items() if present
            }
            if (unit_model, unit_axes) != (self.model, set(self.axes)):
                raise ValueError(
                    f'the unit config is a {unit_model} with axes {sorted(unit_axes)}, '
                    f'not a {self.model} with axes {sorted(self.axes)}'
                )

    def motorconfig(self) -> dict:
        if self.unit_config is not None:
            return json.loads(json.dumps(self.unit_config))
        config = json.loads(_MOTORCONFIG_BASE.read_text())
        config['Microscope'] = self.model
        config['Axis Present'] = {axis: int(axis in self.axes) for axis in AXES}
        return config

    def unit_file(self) -> dict:
        """The unit's file as a 5.0 board reads it (`motorconfig2.json`), made
        from its field one as a unit moved to that firmware has its own made
        (`unit_file.migrated`), with the fans the spec states."""
        unit = migrated(self.motorconfig()).unit
        fan = self.fan
        if fan is None and self.unit_config is None:
            fan = EL0940_FAN
        if fan is not None:
            unit['Fan'] = dict(fan)
        return unit

    def image(self) -> BoardImage:
        config = self.motorconfig()
        if self.dialect == EL0940_DIALECT:
            runtime, files, firmware = _firmware(
                'motor', self.dialect, firmware_packages.MOTOR_BUILD, self.runs_firmware
            )
            files['motorconfig2.json'] = unit_file_bytes(self.unit_file())
        else:
            runtime, files, firmware = _firmware('motor', self.dialect, None, self.runs_firmware)
            ini_dir = _register_table_dir(self.dialect)
            for name in config['IniFiles'].values():
                files[name] = (ini_dir / name).read_bytes()
        # The stage the drivers' model moves is built from this file, which a
        # field or 3.0 firmware reads at boot too; a 5.0 firmware reads its
        # unit file and never this one.
        files['motorconfig.json'] = json.dumps(config).encode()
        files['sim_board.json'] = json.dumps(
            {
                'model': 'tmc5072',
                'chip_select': MOTOR_CHIP_SELECT,
                'timing': self.timing,
                'fclk_hz': self.fclk_hz,
                'start_usteps': dict(self.start_usteps),
                'far_switch_mm': dict(self.far_switch_mm),
                'oracle': self.oracle,
            }
        ).encode()
        return BoardImage(
            runtime=runtime,
            files=files,
            module_path=module_path(self.timing),
            faults={
                **dict.fromkeys(AXES, FAULTS),
                **dict.fromkeys(CHIPS, CHIP_FAULTS),
                **dict.fromkeys(FANS, FAN_FAULTS),
            },
            label=f'[sim motor {self.model} fw {firmware} {self.timing}]',
            oracle=self.oracle,
        )


# The firmware an LED board runs unless a caller names another: the one
# every unit's LED board runs.
LED_DIALECT = 'field'


def led_board_settings(timing: str, oracle: bool) -> dict:
    """The simulated LED board's `sim_board.json`: its chips and their
    wiring, as every LED board's firmware sees them, whoever starts it."""
    return {
        'model': 'led_board',
        'chip_select': LED_CHIP_SELECT,
        'enable_pins': LED_ENABLE_PINS,
        'timing': timing,
        'oracle': oracle,
    }


@dataclass(frozen=True)
class LedBoardSpec:
    """The simulated LED board: which scope, which firmware, which clock."""

    model: str
    timing: str = 'instant'
    # Whether the board reports what its DAC drives and every write to it
    # (`EmulatedBoard.state`, `take_writes`). Off unless a test reads them,
    # as the motor board's is.
    oracle: bool = False
    firmware: str = LED_DIALECT
    # Which of the 5.0 tree's LED builds the board runs, one of
    # firmware_packages.LED_BUILDS: stated with the 5.0 firmware, and with no other.
    build: str | None = None
    # Whether the firmware runs. False is the board at its MicroPython with
    # no firmware file, on the field runtime alone.
    runs_firmware: bool = True
    # The ID its ADC gives: the AD7173-8's, or another for a board whose chip
    # is missing or wrong. The field firmware never asks.
    adc_id: int = ad7173.DEVICE_ID
    # What each channel named reads over its light's current, in mA: none, as
    # on a good board. An old mainboard's sense reads hundreds with nothing lit.
    sense_offsets_ma: Mapping[int, float] = field(default_factory=dict)
    # The channels with no LED: none. The board drives one as any other, and
    # its ADC reads nothing of it.
    empty_channels: tuple[int, ...] = ()
    # What each channel named drives for each milliamp the nominal drive does:
    # 1, as on a good board, within about 1.5 %.
    drive_gains: Mapping[int, float] = field(default_factory=dict)
    # The calibration file it starts with, as the 5.0 firmware saves one: none,
    # as on a board never calibrated. A ratio far off the nominal is a channel
    # the board judges wrong from its start.
    calibration: Mapping[str, list[float]] | None = None
    # The addresses of the devices on its I2C bus, connector J30: none, as on
    # a shipped scope.
    i2c_addresses: tuple[int, ...] = ()

    def __post_init__(self):
        if self.timing not in TIMINGS:
            raise ValueError(f'timing mode {self.timing!r} is not one of {TIMINGS}')
        _refuse_no_firmware_off_the_field_runtime(self.firmware, self.runs_firmware)
        if self.firmware not in (LED_DIALECT, EL0940_DIALECT):
            raise ValueError(
                f'LED firmware {self.firmware!r} is not one of {(LED_DIALECT, EL0940_DIALECT)}'
            )
        if self.firmware == EL0940_DIALECT:
            if self.build not in firmware_packages.LED_BUILDS:
                raise ValueError(
                    f'a {EL0940_DIALECT} LED board runs one of the builds {firmware_packages.LED_BUILDS}, '
                    f'not {self.build!r}'
                )
        elif self.build is not None:
            raise ValueError(
                f'the {self.firmware} LED firmware has no builds: build={self.build!r}'
            )

    def image(self) -> BoardImage:
        runtime, files, firmware = _firmware('led', self.firmware, self.build, self.runs_firmware)
        settings = {
            **led_board_settings(self.timing, self.oracle),
            'adc_id': self.adc_id,
            'sense_offsets_ma': {str(channel): ma for channel, ma in self.sense_offsets_ma.items()},
            'empty_channels': list(self.empty_channels),
            'drive_gains': {str(channel): gain for channel, gain in self.drive_gains.items()},
            'i2c_devices': {str(address): [] for address in self.i2c_addresses},
        }
        files['sim_board.json'] = json.dumps(settings).encode()
        if self.calibration is not None:
            files['cal.json'] = json.dumps(self.calibration).encode()
        return BoardImage(
            runtime=runtime,
            files=files,
            module_path=module_path(self.timing),
            # The ADC's faults, whichever firmware runs: the field firmware
            # never selects the chip, so on it they change nothing. No
            # firmware detects a fault in its DAC, so the DAC offers none.
            faults={LED_ADC: ad7173.FAULTS},
            label=f'[sim led {self.model} fw {firmware} {self.timing}]',
            oracle=self.oracle,
        )


class SimWireBackend:
    """Discovery and open for a simulated scope's boards."""

    def __init__(self, motor: MotorBoardSpec | None, led: LedBoardSpec | None = None):
        # The simulated boards, which a test reaches for faults, the oracle
        # and the USB link. Each is its own firmware process behind its own
        # port, as each is its own USB device on the scope; each is powered
        # here, with the scope, and has booted before a port is opened to it.
        self.motor_board = None if motor is None else EmulatedBoard(motor.image())
        self.led_board = None if led is None else EmulatedBoard(led.image())

    def _boards(self) -> tuple[tuple[str, int, int, str, EmulatedBoard | None], ...]:
        """(device, VID, PID, description, board) for each board a scope can have."""
        return (
            (MOTOR_DEVICE, MOTOR_VID, MOTOR_PID, 'Simulated EL-0940 motor board', self.motor_board),
            (LED_DEVICE, LED_VID, LED_PID, 'Simulated EL-0940 LED board', self.led_board),
        )

    def comports(self) -> list[ListPortInfo]:
        ports = []
        for device, vid, pid, description, board in self._boards():
            if board is None or not board.plugged:
                continue
            info = ListPortInfo(device)
            info.vid, info.pid = vid, pid
            info.description = description
            ports.append(info)
        return ports

    def open(self, **kwargs) -> EmulatedPort:
        port = kwargs.get('port')
        for device, _vid, _pid, _description, board in self._boards():
            if board is not None and port == device:
                return EmulatedPort(board, **kwargs)
        raise SerialException(f'no simulated board at {port!r}')

    def open_file_transport(self, port: str) -> NoReturn:
        raise BoardPortFailedError(
            f'{port}: a simulated board has no files to read or write; a file session '
            f'needs a real board'
        )
