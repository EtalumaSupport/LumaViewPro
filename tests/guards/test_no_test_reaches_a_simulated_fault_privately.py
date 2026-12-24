# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Ratchet on tests that switch a simulated fault through the simulator's own
doors rather than through ``scope.simulation``.

A test of the scope injects a fault the way an integrator does, by name,
through ``scope.simulation``: the member answers on every board family that
produces the fault and refuses by name on one that cannot, so the test does
not depend on which simulator stands behind the scope. A test that sets a
fast board's ``_fail_on`` or a TMCM-6110's ``silent`` itself reaches past the
API into one simulator's internals, and is pinned to that simulator.

Counted: a read, write, call or ``setattr`` of a name only the simulators'
fault doors carry, from any test file, unless the receiver is reached
through ``.simulation`` or is a local named ``simulation``. A test whose
subject IS a simulator or the driver over one, with no scope, uses the
doors as its fixture: such a file is named in ``_OWN_DOORS`` with why, and
is not counted.

The pin is an EQUALITY per file, at the guard's first run: a fall lowers the
file's entry in the same commit that moves its tests; an entry is never
raised.
"""

from __future__ import annotations

import ast

from tests.ast_seams import MemberNames, iter_package_modules

# Names only the simulators' fault doors carry (the fast boards and camera,
# the wire sims' port and board, the TMCM-6110 and FX2 simulators).
_DOOR_NAMES = MemberNames(
    (
        'src/_lumascope/drivers/simulated_ledboard.py',
        'src/_lumascope/drivers/simulated_motorboard.py',
        'src/_lumascope/drivers/simulated_camera.py',
        'src/_lumascope/drivers/sim_wire/port.py',
        'src/_lumascope/drivers/simulated_tmcm6110.py',
        'src/_lumascope/drivers/simulated_fx2.py',
    ),
    {
        '_fail_on',
        'drop_replies',
        'stop_dropping',
        'hold_travel',
        'hold_frames',
        'delay_delivery',
        'release_frames',
        'leave_bus',
        'refuse_write',
        'allow_write',
        'unplug',
        'replug',
        'reboot',
        'drop_next_reply',
        'garble_next_reply',
        'delay_next_reply',
        'split_next_reply',
        'disarm_reply',
        'inject',
        'silent',
        'plugged',
        'lid_open',
        'powered',
        'ignore_stop',
        'break_right_switch',
        'go_silent',
        'refuse_start',
        'allow_start',
        'refuse_stop',
        'allow_stop',
        'refuse_led_write',
        'allow_led_write',
    },
)

# Test files whose subject is a simulator, or a driver over its simulated
# board with no scope: the doors are what they test or their fixture.
_OWN_DOORS: dict[str, str] = {
    'tests/test_simulators.py': 'the fast boards and camera, door by door',
    'tests/test_an_fx2_frame_ends_where_the_device_ends_it.py': (
        'the FX2 stream over a bare simulated FX2, no scope'
    ),
    'tests/test_simulated_camera_stall.py': "the simulated camera's stall, on a bare camera",
    'tests/test_tmcm6110.py': 'the TMCM-6110 driver over its simulated board, no scope',
    'tests/test_no_reply_is_no_reply.py': "the EL-0940 drivers' reading of a dropped reply, at the wire",
    'tests/test_sim_wire_port.py': 'the emulated port itself',
    'tests/test_board_link.py': "the 5.0 link over the firmware tree's own image, no scope",
    'tests/test_el0940_motorboard.py': (
        "the 5.0 motor driver over the motor build's own image, no scope"
    ),
    'tests/test_el0940_ledboard.py': "the 5.0 LED driver over the LED build's own image, no scope",
    'tests/test_sim_wire_link.py': "the motor board's USB link over the emulated port, no scope",
    'tests/test_sim_wire_led.py': 'the LED firmware behind its own emulated port, no scope',
    'tests/test_sim_wire_faults.py': "the firmware simulator's hardware faults and write oracle",
    'tests/test_sim_wire_homing.py': "the motor driver's home on the shipped firmware, no scope",
    'tests/test_sim_wire_motion.py': "the motor driver's moves on the shipped firmware, no scope",
    'tests/test_a_home_is_believed_only_when_it_happened.py': (
        "the motor driver's reading of a home, on the firmware simulator"
    ),
    'tests/test_motor_capability_probes.py': (
        "the motor driver's capability probes on the firmware simulator, no scope"
    ),
    'tests/test_motorboard_fullinfo_legacy_firmware.py': (
        "the motor driver's FULLINFO parse on the firmware simulator, no scope"
    ),
    'tests/test_the_driver_status_is_read_from_the_firmwares_reply.py': (
        "the motor driver's DRVSTAT parse on the 3.0 firmware simulator, which no scope runs"
    ),
    'tests/test_motorconfig_provenance.py': (
        "the motor driver's CONFIG read on the firmware simulator, no scope"
    ),
    'tests/test_led_supports_firmware_stim.py': (
        "the LED driver's STIM probe on the firmware simulator, no scope"
    ),
    'tests/test_led_ack_and_tsr_filename.py': (
        "the LED driver's block ack on the firmware simulator, no scope"
    ),
    'tests/test_serial_safety.py': (
        "the EL-0940 drivers' exchange, lock and acks on the firmware simulator, no scope"
    ),
    'tests/wire_boards.py': (
        'the one builder of the EL-0940 drivers on the firmware simulator, no scope; '
        "it holds the board's first reply for a board still booting at the open"
    ),
}


def _through_simulation(node: ast.Attribute) -> bool:
    receiver = node.value
    while isinstance(receiver, (ast.Attribute, ast.Call, ast.Subscript)):
        if isinstance(receiver, ast.Attribute) and receiver.attr == 'simulation':
            return True
        receiver = receiver.func if isinstance(receiver, ast.Call) else receiver.value
    # A test that took the member set into a local: ``simulation = scope.simulation``.
    return isinstance(receiver, ast.Name) and receiver.id == 'simulation'


def _setattr_name(node: ast.Call) -> str | None:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
    if name != 'setattr' or len(node.args) < 2:
        return None
    target = node.args[1]
    return target.value if isinstance(target, ast.Constant) else None


def private_fault_reaches() -> dict[str, list[str]]:
    """``{'tests/<file>.py': ['<line>: <name>', ...]}`` outside ``_OWN_DOORS``."""
    found: dict[str, list[str]] = {}
    for rel_path, tree in iter_package_modules(('tests',)):
        if rel_path.startswith('tests/guards/') or rel_path in _OWN_DOORS:
            continue
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.Attribute) and node.attr in _DOOR_NAMES:
                if not _through_simulation(node):
                    name = node.attr
            elif isinstance(node, ast.Call) and _setattr_name(node) in _DOOR_NAMES:
                name = _setattr_name(node)
            if name is not None:
                found.setdefault(rel_path, []).append(f'{node.lineno}: {name}')
    return found


# Pinned at the guard's first run. Lower a value in the commit that moves the
# file's tests onto scope.simulation; never raise one.
_PRIVATE_REACH_PIN: dict[str, int] = {
    'tests/test_an_unplugged_fx2_is_removed.py': 1,
    # Pinned when the port's garble, delay and disarm joined the doors
    # (2026-10-16): scope.simulation cannot garble a reply yet.
    'tests/test_sim_wire_led_link.py': 1,
}


def test_no_new_test_reaches_a_simulated_fault_privately():
    found = private_fault_reaches()
    counts = {rel_path: len(sites) for rel_path, sites in found.items()}
    risen = {
        rel_path: found[rel_path]
        for rel_path, count in counts.items()
        if count > _PRIVATE_REACH_PIN.get(rel_path, 0)
    }
    fallen = {
        rel_path: (pinned, counts.get(rel_path, 0))
        for rel_path, pinned in _PRIVATE_REACH_PIN.items()
        if counts.get(rel_path, 0) < pinned
    }
    assert not risen, (
        "A test switches a simulated fault through the simulator's own door. "
        'Inject it through scope.simulation, which names the fault and answers '
        'on every board family; a test whose subject is the simulator or the '
        f'driver over it goes in _OWN_DOORS with why. Sites: {risen}'
    )
    assert not fallen, f'Lower these entries in _PRIVATE_REACH_PIN to the count found: {fallen}'


def test_every_own_doors_file_exists():
    from tests.ast_seams import REPO_ROOT

    missing = [rel_path for rel_path in _OWN_DOORS if not (REPO_ROOT / rel_path).exists()]
    assert not missing, f'_OWN_DOORS names files that are gone: {missing}'
