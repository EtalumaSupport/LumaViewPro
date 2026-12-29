# Driving the scope from another acquisition engine

What an acquisition engine of your own -- Micro-Manager, pymmcore-plus, a lab's own sequencer -- needs to drive the scope as it sets it.

An acquisition engine of your own -- Micro-Manager, pymmcore-plus, a lab's own
sequencer -- decides what each frame is: which light, which exposure, where the
stage is. LumaViewPro's channels and runs make those decisions for its own
acquisitions. An outside engine makes them itself, through the members that
take the scope as set and record what it was when each frame was taken.

### The as-set members

`scope.camera.set_exposure_ms` and `set_gain_db` write
the camera now ([Camera](light-and-camera.md#camera)). `scope.illumination.led_on(channel,
illumination_ma)` and `led_off(channel)` light and darken a channel's LEDs at
the current the engine names ([Illumination](light-and-camera.md#illumination)). `start_move_xy` and
`start_move_z` move the stage, and `start_move_turret` the turret ([Motion](motion.md#motion)).
Which of them the scope has is `scope.capabilities` (`axes`, `has_xy_stage`,
`has_focus`, `has_turret`); a move or a home of a part it lacks is refused
`'axis_absent'` ([Parts a scope does not have](concepts.md#parts-a-scope-does-not-have)).
`session.capture_still()`, with no channel, takes a frame with the camera and
the LEDs as they are ([A still](captures-and-files.md#a-still)). None of
them reads or writes a channel's stored settings, so the engine's exposures and
currents never change what the person at LumaViewPro's window has stored.

### The channel layer is LumaViewPro's

`session.show_channel`, a still named
for a channel, and a run's step put a channel's stored gain, exposure and
auto-gain on the camera. An engine that keeps its own settings calls none of
them, or its next frame is taken at the channel's settings instead of its own.
After a raw camera write, a still's record says the camera holds no channel's
(`held_channel` None).

### A still exposed after the call

Frame validity ([Frames and captures](captures-and-files.md#frames-and-captures)) waits out every change
LumaViewPro recorded. A change it did not make -- another program's light or
shutter, an illuminator on its own driver -- is not recorded, so a still taken
just after it can keep a frame exposed before it. An engine that changed what
the camera sees outside LumaViewPro, and waited for its device to settle, says
so with `exposed_after_call=True`: the still keeps only a frame exposed after
the call, and its record's `judgments` include the `caller` change. The
simulator's `light_outside` stands in for such a light.

```python
from lumascope import FrameValiditySource

scope.illumination.leds_off()
scope.camera.set_exposure_ms(10.0)                 # the engine's exposure
scope.simulation.light_outside(illumination_ma=40) # a light LumaViewPro does not switch
still = session.capture_still(exposed_after_call=True)
record = still.record
assert FrameValiditySource.CALLER in {j.change.source for j in record.judgments}
assert record.held_channel is None                 # the camera as the engine set it
print(still.image.dtype, still.significant_bits)   # the camera's own depth
scope.simulation.clear()
```

Over REST the same still is `POST /api/v1/still` with
`{"exposed_after_call": true}` ([A still](captures-and-files.md#a-still)).

### A move's outcome comes before the next frame's position

A started move
returns its `Operation` without waiting to arrive; the operation ends arrived or raises
([How a move ends](motion.md#how-a-move-ends)). The person at LumaViewPro's window can
stop a move the engine started. An engine reads the move's outcome before it
records a frame at the position it asked for. Over REST that is the move's job,
`completed`, `stopped` with the stop's notice, or `failed` with its notice or
fault ([Jobs](rest.md#jobs)).

```python tier=realistic
# On the simulator's realistic tier, where a move takes time:
moving = scope.motion.start_move_z(6000.0)
moving.stop()                                      # as the person at the window can
```

```python raises=MoveStoppedError:stopped
moving.result(timeout=30)                          # stopped: Z is not at 6000 um
```

### A host that has not homed refuses moves

A session's axes have no position
until its host's startup motion homes them, and again after a fault loses one.
Until then every move is refused `'position_unknown'`
([Bringing a session up](concepts.md#bringing-a-session-up)). An engine that connects to a
host which has not homed, or after a fault, homes the scope (`home()`, over REST
`POST /api/v1/scope/motion/start_home` and its job read until it ends) before its first move.

### Binning and frame size are saved

`scope.camera.set_binning` and
`set_frame_size` are the one writer of each, and save what they set as
LumaViewPro's own `binning` and `frame` settings: the person at LumaViewPro's
window sees the engine's geometry, and the next session opens with it.

A factor the camera does not offer is refused `'binning_unsupported'`; the
factors are `scope.capabilities.camera_binning_sizes` (a Classic's camera
offers 1 alone).

```python
scope.camera.set_binning(2)
assert scope.camera.binning == 2    # taken, and saved as the window's own
scope.camera.set_binning(1)
```

### Control, and its end by silence

An engine that must not be interfered with
takes the control session ([The control session](concepts.md#the-control-session)) and names it on every
call, as the `Control-Session` header over REST
([The control session](rest.md#the-control-session)). A session in which nothing has
acted for 180 s, with nothing it started still running, is silent and ends
([The control session](concepts.md#the-control-session)), so an engine idle
between time points longer than that renews it (`session.renew_control(control_session_id)`; over REST any request
carrying the header, or `POST /api/v1/renew_control` with
`{"control_session_id": ...}`). A refused `take_control` and an ended session are the engine's to report.
Neither is retried behind its back.

## Micro-Manager: Etaluma's device adapter (experimental)

**Experimental.** The adapter works and has driven a real Lumascope from
MMStudio, but it has not yet been run widely, its live view's rate on a real
scope is not yet measured (below), and what it offers may change before it is
final. Report what you find to Etaluma
support with MMStudio's CoreLog and LumaViewPro's support bundle.

Etaluma's Micro-Manager device adapter, `mmgr_dal_Etaluma.dll`, lets MMStudio,
or pymmcore-plus, drive a Lumascope through LumaViewPro's REST server. It is a
REST client of the server ([rest.md](rest.md)): LumaViewPro stays open and owns
the scope, and Micro-Manager acts in a control session of its own. It ships
with LumaViewPro, for 64-bit Windows:
[`micromanager/mmgr_dal_Etaluma.dll`](micromanager/mmgr_dal_Etaluma.dll), in
the installation's `docs/guide/` folder.

### Setting it up

1. Turn LumaViewPro's REST server on: with LumaViewPro closed, set
   `rest_api.enabled` to `true` in its settings file
   ([A real scope](getting-started.md#5-a-real-scope) says where the file
   is). Advanced Settings then shows `REST server: Serving 127.0.0.1:8000`,
   the address the adapter reaches by default.
2. In LumaViewPro, choose the objective; on a turret scope, assign each slot's
   objective. The adapter reads the turret's slots once, when it loads.
3. Copy `mmgr_dal_Etaluma.dll` from there into Micro-Manager's install folder, beside its
   other `mmgr_dal_*.dll` files. It was tested with the MMStudio 2.0.3 nightly
   of 2026-12-12 (device interface 75); a nightly with another device interface
   refuses to load it.
4. In MMStudio's Hardware Configuration Wizard, add `Etaluma` > `EtalumaHub`.
   Its `Host` and `Port` properties name the server, for one that is not
   `127.0.0.1:8000`. The hub offers the devices the scope has; add them all.

### The devices

| Device | Micro-Manager type | What it is |
|---|---|---|
| `EtalumaHub` | Hub | The connection to LumaViewPro. It takes the control session when it loads, named "Micro-Manager", shown read-only as `Control session`, renews it while loaded, and ends it when it unloads. |
| `EtalumaCamera` | Camera | Each snap is a full-depth still (`POST /api/v1/still`), taken after every stage's move has ended and exposed after the snap was asked. Live view and a sequence are a still a frame: the first exposed after the sequence starts, each later one the camera's next frame. Each image of a sequence carries the still's time, `Etaluma-CapturedAt` with `Etaluma-CapturedAtSource`, and on a camera that numbers its frames `Etaluma-FrameId`, so a frame missed between two shows as a gap. `Gain` and `Binning` are LumaViewPro's own. |
| `EtalumaXYStage`, `EtalumaZStage` | XY stage, stage | The stage and the focus. The XY stage's Home homes every axis. |
| `EtalumaLED` | Shutter | The LEDs, one channel at a time: `Channel`, and a `Current <channel> (mA)` per channel, starting at LumaViewPro's stored current. |
| `EtalumaTurret` | State device | The objective turret, on a turret scope: one state per slot, labeled `Slot <n>: <objective>`. |

While the hub holds the control session, LumaViewPro's window and every other
client are refused writes to the scope
([The control session](concepts.md#the-control-session)); unloading the
configuration, or closing MMStudio, hands control back.

### Known limits

- **Live view's rate on a real scope is not yet measured.** Each live frame
  is a full still, the camera's next frame; on the simulated scope that keeps
  the camera's rate. With the shown channel's auto-gain on, live view pauses
  for auto-gain to settle after each change and every 50 frames; a change
  LumaViewPro does not make, such as a sample brightening by itself, is
  followed only at the next of those. A single snap waits for auto-gain to
  settle each time. Set `Exposure` and `Gain` in Micro-Manager for a rate with
  no pauses.
- **A refusal's words are in the CoreLog.** When LumaViewPro refuses a setting
  or a move, MMStudio shows its own generic error; LumaViewPro's reason is in
  MMStudio's CoreLog, and in pymmcore-plus too.
- **The turret has not yet been run on a real turret scope**, only on the
  simulated one.
- **Windows only.** The adapter is built for 64-bit Windows alone.
