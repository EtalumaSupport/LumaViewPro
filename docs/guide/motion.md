# Motion

Homing, moves, moves on the plate, stops, interlocks, jogging and the turret.

### Two names for an axis

`StageAxis` is X, Y and Z, the axes with a position in um: a position, a
limit, a jog and a position to keep take one, and are keyed by it. `Axis`
adds the turret, T, which has a slot and no position, so it names an axis
wherever the turret takes part: an axis's state (`axes_without_position`),
and the axis an outcome names (`PositionOutOfRangeError.axis`, a move's or a
home's that ended short). Each member's value is its letter, so
`Axis.Z == StageAxis.Z == 'Z'`, and over REST an axis is its letter.

### Homing is required

An axis's position is unknown until it is homed, and
again after a fault loses it. While any axis of the scope has no position, a
move of any axis (`AxisStateUnknownError`) and a run's start
(`ProtocolRunRefusedError`) are refused `'position_unknown'`. A position to keep
is refused the same way, but only while one of its own axes has none.
`axes_without_position` names each axis that has none, and why (`unknown` or
`homing`), and the refusal carries it as data: over REST
`{"X": "unknown", "Y": "unknown", "Z": "unknown"}` on a scope with no turret.
A step saved from the live position (`add_step`) is refused the same way, and
a run that loses a position ends `'position_lost'`, the axes in its
`RunOutcome`. A session starts unhomed; the
startup motion ([Bringing a session up](concepts.md#bringing-a-session-up)) homes it.

```python
scope.motion.home()                         # every axis; 'Z' or 'T' homes one
assert scope.motion.axes_without_position == {}
```

`start_home(target)` starts the same home and returns its `Operation` at once. A
home holds the scope ([The holders](concepts.md#the-holders)), its `holder`
`home`, and a second home is refused `'home_in_flight'`. A home can be
stopped only on a board that takes a STOP while it homes (the LS720's, and
not the EL-0940 boards in the field). On any other, a stop while the home
drives is refused (`'home_not_stoppable'`) and the home runs to its end.

A home of every axis takes Z, then the turret, then X and Y, and sends each axis
to its position after home, which differs by model: read `axis_positions` for
where, never assume 0. Z goes no higher than the mounted objective's safe height
(`max_safe_z_um`), and the turret is left on slot 1. A home that ends short
raises with `axes`, those left with no known position, and `homed`, those it
homed; a motor board in the field homes as one command, so there every axis is
in `axes`. With the setting `motion.restore_after_home` on (off as shipped;
Advanced Settings' *Restore Focus and Objective After Home*), it then puts the
turret back on its slot and Z back at its target. Each is put back only when
its position was known before the home, and nothing is while any axis has none.
X and Y stay where the home left them. `home(target, restore=True)` or `restore=False`
decides one home whatever the setting says. A restore that fails raises its
move's error, with every homed axis known.

```python
scope.motion.home(restore=True)             # back on its objective, Z where it was
```

### A position to keep is read at rest

A position you will act on later -- a
step, the session's one bookmark (`session.save_bookmark(axes)`, read by
`session.bookmark` and gone back to by `session.start_go_to_bookmark(axes)`;
`session.save_all_bookmarks()` saves the live Z as the bookmark's Z and as
every channel's focus, as the window's Set All Bookmarks does), a
sweep's center -- is read while its axes are still, by
`scope.motion.positions_to_keep`. It is refused `AxisMovingError` (`'axis_moving'`)
while an axis it names moves, and `AxisStateUnknownError` (`'position_unknown'`)
while one of them has no position: a number is never
answered for a position the controller cannot vouch for. Its `then`
is the words that end the refusal a person reads, "Please home the scope, then
<then>."; left out, the refusal reads "Please home the scope, then try again."

```python
kept = scope.motion.positions_to_keep(
    ('X', 'Y', 'Z'), then='save the step'  # ends the refusal: "Please home the scope, then save the step."
)
print(kept['Z'])
```


### Moves

A move is asked for by what it moves, in stage micrometers.
`move_xy(x_um, y_um)` moves X and Y as one request, an axis given as None left
where it is. `move_z(z_um)` moves the focus, and `move_xy_by` and `move_z_by`
move by a distance. Each returns once the move has ended. A target outside an
axis's limits is refused before anything drives (`PositionOutOfRangeError`).
The limits are `axis_limits(axis)`; the turret's are None, since it moves by
slot. The refusal's `requested` and `limits` (`min`, `max`) are in its `unit`:
`um` for a stage position or distance, `mm` for a plate position, `slot` for a
turret slot. A move of an axis the scope lacks is refused `'axis_absent'`
([Parts a scope does not have](concepts.md#parts-a-scope-does-not-have)):
ask `scope.capabilities.has_xy_stage` and `has_focus`, and read `axis_limits`
rather than assume the numbers below, which are the simulated LS850's.

```python
scope.motion.move_xy(x_um=60000.0, y_um=40000.0)
scope.motion.move_z(4000.0)
scope.motion.move_z_by(-50.0)
print(scope.motion.axis_positions)        # each axis's position and state
print(scope.motion.axis_limits('Z'))
```

A Z move to a place approaches from below, so the gears' backlash is taken up
the same way every time. A move by a distance does not, unless asked
(`approach_from_below=True`).

### Moving in plate terms

`scope.motion.move_to_well` and `move_to_plate`
move X and Y on the selected plate, in plate millimeters
([Two frames](concepts.md#two-frames)). Z stays in stage micrometers, so a
`PlateLocation` for `move_to_plate` gives Z as None.

```python
from lumascope import PlateLocation

scope.motion.move_to_well('B2')                # to the well's center
scope.motion.move_to_plate(at=PlateLocation(x_mm=23.38, y_mm=20.24, z_um=None))
print(session.plate_position)                 # X, Y in plate mm; Z in um
```

A plate is wider than the stage reaches, so `move_to_plate` refuses a point
past the travel (`PositionOutOfRangeError`, stating the reachable range). That
range on X or Y is `plate_reach(axis)`, in plate mm, to draw or check before a
move. For a point picked on a picture of the plate, `move_to_plate_nearest`
goes as near it as the stage reaches instead, and returns the point it went to:

```python
went = scope.motion.move_to_plate_nearest(PlateLocation(x_mm=0.0, y_mm=0.0, z_um=None))
print(went)                                                  # the nearest point reached, in plate mm
```

The well the stage is going to, to mark on a picture of the plate, is
`runtime_state.target_well()`: a `TargetWell` whose `well` is a `PlateWell`
(its `column` and `row` from 0, and its `label`), or a `NoWell` whose `reason`
says why there is none (`no_stage`, `target_unknown`, `no_wells`,
`off_plate`). A display drawing one plate passes its `labware_id` and
`stage_offset`, so the well is on the plate it draws.

```python
well = scope.runtime_state.target_well().well
print(well)                     # PlateWell(column=1, row=1, label='B2') after move_to_well('B2')
```

### Calibrating the LS720's XY stage

Where a plate sits against the stage differs a little from one LS720 to the
next. `scope.capabilities.has_xy_calibration` is True on a scope whose owner
calibrates that, and False on every other. A person centers two corner wells of
a 1536 well microplate, A1 and AF48, best with a 4x objective:

```python norun
from lumascope import StagePosition

wells = scope.motion.xy_calibration_wells()
scope.motion.move_xy(x_um=wells.a1.x_um, y_um=wells.a1.y_um)
# the person centers A1 under the crosshairs
at = scope.motion.target_positions
a1 = StagePosition(x_um=at['X'], y_um=at['Y'])

wells = scope.motion.xy_calibration_wells(a1_centered=a1)
scope.motion.move_xy(x_um=wells.af48.x_um, y_um=wells.af48.y_um)
# the person centers AF48
at = scope.motion.target_positions
af48 = StagePosition(x_um=at['X'], y_um=at['Y'])

scope.motion.calibrate_xy(a1, af48, index_position=wells.index_position)
```

`calibrate_xy` does not move the stage. It changes what its position reads, so
read positions and limits again after it. Protocol steps, tiles and bookmarks
are places on the plate, so they all move with the calibration: a step placed
by eye before it lands off by the change. Two wells that are not the plate's
corners, or an AF48 nobody centered, are refused `XyCalibrationRefusedError`,
and the calibration in use stands. A calibration replaces the one before it and
lasts until the scope is disconnected. `clear_xy_calibration` goes back to the
shipped values.

### Started moves

Each X, Y and Z move has a `start_` form that returns at
once with an [`Operation`](python.md#operations): wait on `result()`, or
`stop()` it. A move's `stop()` sends the board a STOP while the move still
runs, which halts every axis, so a run whose move it cuts short ends as any
STOP ends it. It ends that move alone: what else was asked for and has not
begun still runs, so a script that stops its own move can move again. It is
not a press of Stop: unlike `stop_motion()`, which also keeps every move and
home asked before it from beginning, it does not end a manual recording. A
stop of an operation that has ended does nothing, so a late stop never halts what took the axis after it.

```python
moving = scope.motion.start_move_z(3000.0)
moving.result(timeout=30)                   # None once the move has ended
```

Over REST every move is its `start_` form, a home is `start_home`, and the
waiting forms above are in-process: `POST /api/v1/scope/motion/start_move_z`
with `{"z_um": 4000.0}` answers `202` with its job; `GET
/api/v1/jobs/<id>` with `Prefer: wait=60` waits for it, and `POST
/api/v1/jobs/<id>/stop` is its `stop()` ([Jobs](rest.md#jobs);
[the motion example over REST](../api_examples/motion.sh)).

### How a move ends

A move that does not end where asked raises a
`MoveNotCompletedError`. It is a `MoveStoppedError`, a notice, when someone
stopped it (`'stopped'`) or the lid was opened while it moved
(`'lid_open_mid_move'`). It is a `MoveSupersededError`, quiet, logged and
shown to nobody, when a newer move or a home took its axis (`'superseded'`):
whoever gave that command asked for it. It is a `MoveFaultError`, a fault, when the board failed, stalled or lost the axis,
which leaves the axis unknown until homed again. A window's request queued
behind that window's failed move, asked while the axis's position was still
known, is a `MoveBehindAFailureError` (`'behind_a_failure'`), quiet: the
failure the person was shown answers it. A script's or a REST client's
request after a failure is refused `AxisStateUnknownError`.

### Stopping

`stop_motion()` is the press of Stop: it halts every axis at once, whoever
started the move, and ends the live run (`'stage_stopped'`) and a manual
recording, even when the STOP itself is then refused or fails. Every STOP the board is sent
halts every axis. So when a STOP cuts a run's move short, the run ends the same
way whoever sent the STOP, even when it was the `stop()` of an earlier move of
your own. No holder and no control
session refuses a stop. It is refused when a motorized scope's controller is
not connected (`'not_connected'`), and while a home drives on a board that
cannot stop one (`'home_not_stoppable'`); on a scope with no motors it is
taken, with nothing to halt. A board that does not take the STOP
raises `MotorStopFailedError`: the stage may still be moving.

### Motion you did not start

`wait_until_finished_moving()` returns once every
axis moving now has stopped, and raises if one did not stop well.
`target_positions` answers where each axis was last commanded to go, and
None for an axis whose position is not known. A move you started is judged by
its own operation's `result()`. Whether anything moves now is one read,
`session.status` (`GET /api/v1/status`): an axis in `axis_positions`, or the turret in
`turret_status`, whose `state` is `moving` or `homing` is moving. The wait is
in-process. A REST client polls `status`, or hears each axis's state change on
the event stream's `position` events.

### Interlocks

The LS720 refuses an X or Y move, and a home of X or Y, with its lid open
(`'lid_open_before_motion'`); Z moves with the lid open. A lid opened during
an X or Y move stops all three axes (`'lid_open_mid_move'`). With the stage unpowered, a home and a run's start are
refused (`'stage_unpowered_before_motion'`); a move is not checked against the
stage's power. `read_interlocks()` asks the board which are tripped now. No other
model has one.

### Fans

A motor board on the 5.0 firmware drives the unit's fans: the on/off fan,
`high`, `low` or `off`, and the PWM fan, a percent from 0 to 100.
`scope.capabilities.fans` names the ones fitted (`Fan.ON_OFF`, `Fan.PWM`);
it is empty on every earlier firmware, and None when the board would not
state its fans. `read_fans()` answers what each is doing now and the
tachometer's count, during a run or a home as well. The board counts the
tachometer once a second, so a count read just after a set is from before
the fan settled: a caller in the process that shows the fans calls the
session's `start_fan_watch(listener)`, which reads now and once a second
after until its operation is stopped, and a REST client polls `read_fans()`.
A watch whose read fails reports it once and ends with it. One asked for
as the session closes is refused `'session_closing'`. Both fans pulse one
tachometer line: with both fitted (`capabilities.tachometer_shared`) the
count is neither fan's speed, and says only whether pulses arrive. `set_on_off_fan(speed)`
and `set_pwm_fan_pct(pct)` set a fan and store the choice, which every
bring-up sets again; `on_off_fan` and `pwm_fan_pct` read the stored choice,
None when the fan runs as the board started it. A fan the unit lacks is
refused `'not_on_this_scope'`. The fans cool the electronics: a stored `off`
is told at every start.

### The turret

A scope with a turret (`scope.capabilities.has_turret`) moves
it by slot, 1 to 4: `move_turret(slot)`. `turret_status` answers its slot,
or `TurretStatus('unknown', None)` while it is not known; None means the scope
has no turret. A turret move is three moves: Z lowered, the turret turned, and
Z put back (`restore_z=False` leaves Z down, for a caller that sets Z next).
`turret_status` says `moving` until all three have ended, so read the slot once
its state is `idle`.
A recording refuses it. `start_move_turret(slot)` starts the same change and
returns its `Operation` at once. Its `stop()` sends the board a STOP while
the change runs, which halts every axis, as a move's does ([Started
moves](#started-moves)); it is not a press of Stop. A change that is
stopped leaves the slot unknown and Z where the stop left it, parked or part
way back; one stopped before it began moves nothing and keeps its slot. The objective is the slot's assignment
([Bringing a session up](concepts.md#bringing-a-session-up), `session.objective_id`).
`session.select_objective(objective_id)` turns the turret to the slot that
has it, refused `'turret_objectives_unassigned'` when no slot has it and
`'objective_in_several_slots'` when two do; with no turret it records the
objective and moves nothing. `session.start_select_objective` starts that change without
waiting, the form a REST client calls. `session.turret_objective(slot)`
answers what a slot holds, None for nothing, `session.turret_objectives`
answers every slot at once (empty on a scope with no turret, where
`turret_objective` refuses), and
`session.clear_turret_objective(slot)` leaves it unassigned.
`session.turret_slot_questions(protocol)` answers what a protocol needs to
know of the slots: a step whose objective is in two slots and that recorded
none, or whose slot now holds another objective, is refused by a run until its
question is answered (`point_steps_at_turret_slot`). Each question's
`message` is its words for a person, its steps numbered from 1, as
LumaViewPro's Turret Slot box shows them.

```python model=LS850T
# A scope with a turret: the simulated LS850T, simulated_scope=SimulatedScope(model='LS850T').
session.assign_turret_objective(2, '10x Oly')
scope.motion.move_turret(2)
print(scope.motion.turret_status)
print(session.objective_id)                 # '10x Oly', slot 2's objective
```

### Jogging

`start_jog(axis, steps, coarse=...)` moves X, Y or Z by `steps` of
the active objective's fine or coarse jog step: `1` or `-1` for one step, a
fraction or a multiple for a gesture that scales it. `coarse` is always named,
never passed by position. A jog is refused while any axis of the scope has no
known position, before the objective is asked, so its refusal says to home the
scope. With the objective unknown the step cannot be sized, and the jog is
refused `ObjectiveUnknownError`: on a new install with no turret
`'objective_not_confirmed'`, on a turret scope `'slot_unassigned'` and the
other slot reasons. Answer the objective question first ([The plate, the objective and the
model](concepts.md#the-plate-the-objective-and-the-model)).
`jog_step_um(axis, coarse=...)` answers the step itself, for showing it.
A jog that would pass either end of travel goes to that end, logged quietly
and never shown, since a person driving by hand asks for as far as it goes;
`move_z_by` and `move_xy_by`, which move an exact distance, refuse instead.

```python
step_um = scope.motion.jog_step_um('Z', coarse=False)            # the fine step, in um
scope.motion.start_jog('Z', 1, coarse=False).result(timeout=10)  # one fine step up
```

A jog asked while one is under way on its axis adds to it, as every move by a
distance does (`start_move_z_by`, `start_move_xy_by`): the stage travels both.
The earlier jog's operation ends at once, `MoveSupersededError`,
though its distance is still traveled, so only the last jog's operation ends
with the motion: wait on the last one's `result()`.

### Centering on a point

`start_center_on(x_fraction, y_fraction)` moves X
and Y so a point of the camera's frame comes to its center. The point is a
fraction of the frame's width from column 0 and of its height from row 0, in
the frame as `capture_still().image` has it. Row 0 is the top of the
picture, as in the live view and a saved file. A fraction is the same place on the sample at
any binning. The stage moves to X's and Y's positions as the board reports
them when it is asked, plus the point's distance: asked while X or Y moves,
it replaces the move under way, whose operation ends
`MoveSupersededError`. Its refusals are an absent X or Y, an unknown position and
the motion gate's, as a jog's; then `ObjectiveUnknownError` or
`PixelSizeUnknownError` when no distance can be measured; then
`'position_unread'` when the board does not report X or Y. A point past the
travel is not refused: each axis goes as near it as it reaches, an axis past
an end to that end, as a jog does; a place that must be reached exactly is
`start_move_xy`'s, which refuses past the travel.
`runtime_state.frame_point_distance(x_fraction, y_fraction)` answers the
distance without moving, refusing as `start_center_on` does when it cannot be
measured.
`runtime_state.frame_point_plate(x_fraction, y_fraction)` answers a
`FramePointPlate` whose `location` is the point's position on the plate, or
the refusal that says why it is not known (no X or Y, X or Y not homed, no
distance measurable), raised to no one.
