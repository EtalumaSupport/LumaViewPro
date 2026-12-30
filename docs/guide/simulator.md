# The simulator

The simulated scope: its tiers, its models, and the faults it injects.

`simulate=True` builds a scope whose boards and camera are simulated, and every
member works on it as on the hardware, so a program can be written and tested
before it meets a scope. The camera images a specimen fixed to the stage, so moving the
stage moves the image. It is the model the settings declare (`microscope`,
shipped `LS850`), so on the shipped settings the simulated scope is an LS850.
Its camera is `SimulatedCamera-3840x2160` on an EL-0940 model, and the FX2
camera on a Classic. A frame is the stored frame size (`frame`), cut from the
sensor: 1900 x 1900 on the shipped settings, not 3840 x 2160.

Every channel the model has lights the specimen. The fluorescence channels
are far dimmer than BF, PC and DF: on the `fast` tier at 50 mA, 20 ms and
2 dB an Ex405, Ex488 or Ex589 frame's brightest pixel is about 3 of 255, and
at 100 mA, 100 ms and 10 dB about 75. A dark fluorescence frame is the
specimen, not a fault; raise the current, the exposure or the gain to see it.

The simulated camera's auto-gain follows the light over several frames, as a
camera's does: after a 4 times light change it holds still in about 30 frames.
Its target is a share of the specimen's own gray levels, not the average of
the picture.

The simulator's surface -- `SimulationAPI` (`scope.simulation`),
`SimulatedScope` (the `simulated_scope=` of `create`) and every type only those two
take, hold or return -- is outside the freeze: it may change in any
4.x release ([the API guide's What freezes](../api-guide.md)). It carries no version of its own: it
ships with the release.

### Tiers

`settings['simulator_tier']` in the settings handed to `create`
chooses the fidelity:

| Tier | What is simulated |
|---|---|
| `fast` | A stand-in for each driver, with no timing: moves and homes end at once. For tests. |
| `firmware` | The production drivers, talking to the boards' real firmware run in a MicroPython process; the motors move at once. |
| `realistic` | The same firmware, its motors moving at the speed fitted to bench moves, so a move or a home takes seconds. Shipped. |

The tiers are the EL-0940 board's. `firmware` and `realistic` need a
MicroPython runtime on the machine. LumaViewPro carries one for macOS. A
Linux x86_64 machine builds its own with `build_sim_runtime.sh`, in the
source tree's `sim_wire/runtime` folder under the drivers. Windows has
none, so on Windows every simulated session runs `fast`. Where there is none, the session runs `fast` and tells why, once,
as `'simulator_tier_fallback'`; `status.simulator_tier` names the tier that runs. A Classic model is simulated as its own devices
behind the production drivers, the same on every tier: the FX2 camera and LED
board, and on the LS720 the TMCM-6110 motor board.

`settings['simulator_firmware']` chooses the firmware the EL-0940 motor board
runs on the `firmware` and `realistic` tiers: `field` (shipped), the firmware
in the field, or `5.0`, the 5.0 firmware's motor build behind its own driver.
`settings['simulator_led_firmware']` chooses the LED board's the same way:
`field` (shipped) or `5.0`, the 5.0 firmware's LED build for the boards in
the field behind its own driver. The two are chosen apart, so a scope can
have one board on each firmware. The `fast` tier and a Classic model run no
firmware and read neither.

A test of your program brings its session up on the `fast` tier and closes
it after. The settings it hands `create` are only what the test changes;
`create` completes them from the shipped settings, so the session starts as a
new install does, whatever this computer's own settings are. With no
`settings_file`, nothing the test writes is saved, and the live folder in the
test's own folder keeps its captures there. `configure_logging(log_files=False)`
opens no log file; LumaViewPro's warnings and errors still reach the logging
of the process, under the `LVP` logger, so in a script with no logging of its
own they print to the terminal (Python's fallback for a record nothing
handles), an injected fault's among them, and under `pytest` they are the
test's captured log. `logging.getLogger('LVP')` routes or quiets them. `pytest` is not in what the install script puts in place:
`venv/bin/python -m pip install -r requirements-dev.txt` in the LumaViewPro
folder installs it (`venv\Scripts\python` on Windows):

```python
import pytest

import lumascope
from lumascope import ScopeSession


@pytest.fixture
def session(tmp_path):
    lumascope.configure_logging(log_files=False)
    session = ScopeSession.create(
        {'simulator_tier': 'fast', 'live_folder': str(tmp_path / 'capture')},
        simulate=True,
    )
    try:
        session.startup_motion()
        yield session
    finally:
        session.shutdown()
```

A saved still and a run are refused (`'objective_not_confirmed'`, or
`'slot_unassigned'` on a model with a turret) until the test confirms the
objective the session proposes (`session.objective_question`), as a new
install's are; `capture_still`, which saves nothing, is not.

### Faults

`scope.simulation` injects what the hardware can do wrong, through
the same production driver path a real fault takes: a board that drops replies,
a camera removed, an axis held part of the way, an open lid. Each is a
write, refused under another's control session, refused on a real scope
(`'needs_simulated_scope'`), on a board the scope lacks (`'fault_unknown'`) and
on a board that cannot show it (`'not_injectable_on_board'`). `injected` answers every fault
asked for since the last `clear()`, a one-shot fault already spent among them,
and `clear()` removes it all.

Which board can show a fault depends on how the model is simulated. Each
member's own fault, and its arguments, are in the
[reference](../api-reference.md#SimulationAPI):

| Member | Fast | Firmware, realistic | Classic |
|---|---|---|---|
| `drop_replies` | motor | motor, LED | refused |
| `start_hold_axis` | motor | refused | refused |
| `interlock` | refused | refused | TMCM-6110 |
| `remove_camera` | camera | camera | FX2 |
| `refuse_camera_write`, `light_outside` | camera | camera | refused |

On the firmware tiers the LED board's lost line is its echo, so its command
still succeeds; `drop_replies`' `count=None` and `command=` are the fast motor
board's alone, refused `'argument_not_on_board'` elsewhere.

On a Classic the TMCM-6110 is `Board.MOTOR` and the FX2 `Board.LED`, so
`remove_camera()` there takes the LEDs with the camera, as pulling a Classic's
one cable does.

`start_hold_axis` halts the axis's next move part of the way and returns an
operation done once it has halted there (over REST, a job). So a caller acts
on a move while it travels, without a clock. The move travels on after
`clear()`. A hold that a stop, a home or `clear()` ends first raises
`HoldEndedError`, and one a new target on the axis ends raises
`MoveSupersededError` (`'superseded'`).

A fault is armed for the next command, not the one in flight. A removed camera
stays removed after `clear()`, as on a real scope: nothing reconnects a part
during a session.

```python tier=realistic
scope.simulation.drop_replies('motor', 1)   # the motor board misses its next reply
print(scope.simulation.injected)
```

```python raises=MoveFaultError:driver_failed
scope.motion.move_z(4000.0)                 # driver_failed: the board missed the target; home Z
```

```python
scope.simulation.clear()
scope.simulation.remove_camera()            # as if its cable were pulled
assert 'camera' in scope.unconnected_parts
```

```python raises=HardwareCommandRefusedError:not_connected
scope.camera.set_gain_db(2.0)               # not_connected, until a restart
```

```python model=LS720
# A Classic's TMCM-6110: the simulated LS720, simulated_scope=SimulatedScope(model='LS720').
scope.simulation.interlock(lid_open=True)
print(scope.motion.read_interlocks())
```

```python raises=HardwareCommandRefusedError:lid_open_before_motion
scope.motion.move_xy(x_um=1000.0)           # lid_open_before_motion
```

### Faults armed before bring-up

`create` also arms a fault before bring-up, so what bring-up does with it is
what a test sees. The simulated scope is one record,
[`SimulatedScope`](../api-reference.md#SimulatedScope), passed as
`create(settings, simulate=True, simulated_scope=SimulatedScope(model='LS850T'))`.
Its fields, each with its reference entry:

- `model` builds the scope as another model than the settings declare. A
  model with no motor board (LS460, LS560, LS620) has no board to name it,
  so it runs as the settings' model and is told its motor controller was not
  found, as on the bench; to simulate one as itself, declare it as
  `microscope` in the settings too.
- `camera_present=False` brings it up with no camera.
- `camera_supports_high_conversion_gain=True` gives the camera a switchable
  conversion gain, as an IDS camera has. The simulated camera's alone: it is
  refused `'needs_simulated_camera'` on a Classic model or with
  `camera_present=False`.
- `classic_running_lumaview_firmware=True`, on a Classic, finds the FX2 still
  running LumaView's firmware, as a Classic LumaView ran last is until it is
  power-cycled.
- `slide=Slide.RONCHI` puts a Ronchi ruling on the stage in place of the
  cells (`ronchi_lines_per_mm` its pitch), and `slide=Slide.IMAGES` a folder
  of pictures, one per channel (`slide_images`); `Slide.CELLS` is the default.
- `drift=True` moves the slide a pixel a frame, so a stream looks alive; a
  measurement wants the default, a still slide.
- `focal_spread_um` puts the sample's focus up to that far from where the
  startup motion leaves Z, so every session needs a real autofocus. Without
  it the simulator's startup motion ends with Z at the sample's plane, so a
  frame is in focus with no autofocus; a real scope's leaves Z where its
  board's home ends it (on the LS850, 4000 µm), not at the sample's focus.
  Like the conversion gain, it is the simulated camera's alone.
- `file_stall=SimulatedStall(after_s=..., for_s=...)` stalls the save drive
  `after_s` seconds after bring-up, for `for_s` seconds.
- `refused_camera_writes` has the camera refuse a setting's writes from
  bring-up on, so bring-up meets them.
- `unidentified_usb_devices` adds devices whose descriptor Windows could not
  read, as Device Manager lists them. A simulated scope's USB census,
  `scope.diagnostics.read_usb_census()`, is its own parts, never the host's
  devices.
- `unit_config` takes a unit's own `motorconfig.json`, an OEM unit's included,
  and brings the scope up as that unit: under the name its board reports, on
  the axes the file marks present, with its optics. A simulated motor
  firmware boots the file, so it runs on the `firmware` and `realistic`
  tiers, on a model with an EL-0940 motor board, and is refused anywhere
  else. With `simulator_firmware` `field` the board boots it as it stands,
  its travel included. With `5.0` the board holds the unit file made from
  it, as a unit moved to that firmware does, and states its own travel; a
  file none can be made from is refused.
- `boards_without_firmware` names the EL-0940 boards, `Board.LED`,
  `Board.MOTOR` or both, that run their MicroPython and no firmware at
  bring-up, as a new board or a cut install does. The scope comes up without
  each, its part in `bring_up_record` `no_firmware`, as a real scope does,
  and each is still offered its update (`firmware_offer`). A simulated board
  takes none: one asked for is refused or fails at the next start. Only a
  board's MicroPython runs it, so it is refused on the `fast` tier, on a model
  whose board is not an EL-0940, and with a `unit_config` or `motor_fan`
  beside the motor board, which only its firmware reads.

The REST server with no window, started with `--simulate`, takes no `SimulatedScope`, so a REST
client has none of them; the server reads the tier from its installation's
settings (`--installation`, else its own; [Serving
it](rest.md#serving-it)). Over REST the faults are at
`/api/v1/scope/simulation/<member>`.

LumaViewPro and the REST server started with `--simulate` read the
installation's settings and save nothing back. A setting changed on the
simulator holds for that run only, and the `data/current.json` that a real
start reads is left as it was. A program that wants a simulated session's
writes saved hands `create` a `settings_file`.
