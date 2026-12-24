# Light and camera

Channels, the LEDs, the shown channel, and the camera's settings.

## Illumination

**Channels.** A channel is a way of imaging the sample: brightfield (`BF`),
phase contrast (`PC`), darkfield (`DF`), a fluorescence channel named for its
excitation (`Ex405`, `Ex488`, `Ex550`, `Ex589`, `Ex640`), or luminescence
(`Lumi`), which lights nothing. `Ex550` and `Ex640` are names the release
knows that no model in its catalog carries. Which channels this scope has, and which LEDs
each drives, is `scope.channel_identity`. A channel is always named, never
numbered: a number where a channel is taken is refused.

```python
for channel in scope.channel_identity.channels:
    print(channel.key_name, channel.label, channel.led_addresses)
print(scope.channel_identity.find('BF'))   # one channel by its key, None if absent
```

Before fluorescence channels were named for their excitation they were named
for an LED: `Blue`, `Green` and `Red` are the LEDs at addresses 0, 1 and 2,
which a stock unit names `Ex405`, `Ex488` and `Ex589`. The names are not
colors: `Blue` is not `Ex488`. A file written under an old name is read as this
unit's fluorescence channel on that LED, or as the stock channel where no unit
is known. A caller's old name is refused, as any unknown one is
(`'channel_unknown'`, or `'not_a_setting'` in a settings path): name the channel
by its key, from `scope.channel_identity`.

**LEDs.** `led_on(channel, illumination_ma)` lights a channel's LEDs and
answers the current commanded ([Intent and what was delivered](concepts.md#intent-and-what-was-delivered)).
`led_off(channel)` and `leds_off()` turn them off. A current above zero but
below one of the board's steps is raised to one step, and one above the board's
ceiling, `scope.capabilities.max_led_ma`, is lit at the ceiling and reported
(`'value_clamped'`). One below zero is refused
(`'out_of_range'`). A board that limits the current across all its channels
states it in `scope.capabilities.max_led_total_ma` (None for a board with no
such limit), and a light that would take the currents lit past it is refused
`'led_total_exceeded'` with nothing written. Lighting a channel this scope lacks, or one with no LED
(`Lumi`), is refused `'not_on_this_scope'`; turning one off is done, with nothing written. One the release does not know is
refused `'channel_unknown'`. A write the LED board does not answer raises
`BoardNoReplyError`, and the LED then reads `LedState.UNKNOWN` until it is
written again.

```python
scope.illumination.led_on('Ex405', 50)
print(scope.illumination.led_states)  # one LedReading per board address
scope.illumination.leds_off()
```

Over REST: `POST /api/v1/scope/illumination/led_on` with
`{"channel": "BF", "illumination_ma": 5.0}` answers the current commanded,
and `POST /api/v1/scope/illumination/leds_off` with `{}` turns every LED off.

**Who holds the LEDs.** The illumination API keeps which LED is lit, at
what current, and who holds it. A run, an autofocus, a diagnostic or a home holds the LEDs for its length, and a write
from anyone else is refused `'scope_held'`. While a recording
runs, lighting an LED that is dark or at 0 mA is refused the same way.
Changing the current of an LED lit above 0 mA, and turning one off, are open. Work that borrows the
light and gives it back reads it first and restores it after
(`led_states`, then `restore_led_state` with what it answered).

**The shown channel.** LumaViewPro shows one channel at a time, and so does
the session. `session.shown_channel` answers which channel is shown and
whether it is lit (`GET /api/v1/shown_channel`), the read a client makes
before it names a capture. `session.show_channel(channel)` makes it the shown
channel: every other LED is turned off, the channel is lit at its stored
current if the channel shown before was lit, and its stored gain, exposure and
auto-gain go on the camera. With no camera connected, the channel is still
shown and the camera half is skipped. A new session shows `BF`, dark.
`session.light_shown_channel(lit)`
lights or darkens it at its stored current, and puts its stored camera
settings back on the camera. A channel's settings reach the camera only these
two ways, when a run's step or a go-to-step shows it, or when the shown
channel's settings are written. Its `lit` is
what the LEDs read, whoever lit or darkened them: after a raw
`illumination.leds_off()` it is dark, and the next channel shown is dark too.
Each move of the shown channel and each LED change is an event
([Events and listeners](python.md#events-and-listeners);
[The event stream](rest.md#the-event-stream)).

```python
print(session.show_channel('BF'))           # ShownChannel(channel='BF', lit=False)
print(session.light_shown_channel(True))    # lit at BF.illumination_ma
session.light_shown_channel(False)
```

Over REST: `POST /api/v1/show_channel` with `{"channel": "BF"}`, and
`POST /api/v1/light_shown_channel` with `{"lit": true}`.

## Camera

**Where things are.** The camera's settings are `scope.camera`, and taking
frames is `scope.imaging`. One member writes each setting, and the settings LumaViewPro
keeps (binning, frame size, image mode) are saved by that member, whoever calls
it.

**A write applies or raises.** Every camera write either took effect or raises.
A gain, exposure or black level past the camera's declared range is set at the
range's end and reported once, a `'value_clamped'` notice on the event stream.
The range for gain and exposure is `scope.camera.setting_limits`, read again
after each change of the camera's readout, since a pixel format or a binning
moves it. A window's slider reads `scope.camera.known_setting_limits`: the same
range, None where `setting_limits` raises (a read of the range that failed),
and both answer None with no camera, so a display never fails; a write's bound is never it. A value no range makes sense of -- not a finite number, an exposure
of 0 or below, a gain or black level below 0 -- is refused
(`ArgumentRefusedError`).

A value the camera refused or did not answer, or a write whose read failed, is
the fault [`CameraSettingFailedError`](../api-reference.md#CameraSettingFailedError),
and its `reason` says which. One setting can take several node writes, and the
camera may take some of them before it refuses one. So a refusal's `in_effect`
is the value in effect on the camera for the setting, read after the refusal
(None when that read fails), and its words say so. Each setter answers what the
camera now runs, which may differ from what was asked. It answers None when the
camera took the write and its value could not be read back.

```python
gain = scope.camera.set_gain_db(3.3)
exposure = scope.camera.set_exposure_ms(5.0)
print(gain, exposure)
print(scope.camera.setting_limits)          # the gain and exposure range in force
print(scope.capabilities.camera_limits)     # the frame limits, read once at connect
```

```python
gain = scope.camera.set_gain_db(999.0)      # past the range: set at its end, and told
assert gain == scope.camera.setting_limits.max_gain_db
```

```python raises=ArgumentRefusedError:out_of_range
scope.camera.set_exposure_ms(0.0)           # out_of_range: an exposure takes a number above 0
```

Over REST most camera setters are a `PUT` on their read's URL
([Routes](rest.md#routes)): `PUT /api/v1/scope/camera/gain_db` with
`{"gain_db": 3.3}` answers the gain now in effect, and a channel's own
settings are `PUT /api/v1/channel_settings`.

**Held and fresh reads.** Most settings have two reads. The held read, a
property named for the setting (`gain_db`, `exposure_ms`, `binning`,
`frame_size`, ...), answers what the camera last took or reported, with no call
to the camera, and is None whenever that is unknown. The fresh read, `read_*`
(`read_gain_db`, `read_exposure_ms`, ...), asks the camera now and raises
`CameraReadFailedError` when it does not answer. It asks from the camera's
lane, after whatever camera command is queued there, so it never lands inside
a write. A run, a home or a control session does not refuse it.

```python
print(scope.camera.gain_db, scope.camera.read_gain_db())
```

**A raw write and a channel's settings.** The camera's setters are raw writes:
`set_gain_db`, `set_exposure_ms` and `set_auto_gain` change the camera now. The written values stand until a channel's settings are put back:
`show_channel`, `light_shown_channel`, a run's step, `go_to_step`, or a write
to the shown channel's gain or exposure. Until then a still takes its frame with them, its record's
`held_channel` None. A channel's own gain, exposure and auto-gain are its stored
settings, which a capture of that channel uses:
`session.set_channel_settings('BF', gain_db=..., exposure_ms=..., auto_gain=...)`. A script that images a channel
sets the channel's settings. A raw write is for work on the camera itself.

**Auto gain and exposure.** `set_auto_gain(mode, settings)` and
`set_auto_exposure(mode)` take `CameraAutoMode.OFF` or `CONTINUOUS` (`"off"`
or `"continuous"` over REST), the closed set their reads answer; a read also
answers `ONCE` while a one-shot auto-gain the window started is still
running. Over REST `set_auto_gain` is a `POST`, since it takes its settings
with the mode: `POST /api/v1/scope/camera/set_auto_gain` with `{"mode":
"continuous", "settings": {...}}`; `set_auto_exposure` is `PUT
/api/v1/scope/camera/auto_exposure`.
Auto-gain is armed with an `AutoGainSettings`,
its target and the bounds it settles in, given with `CONTINUOUS` and only
with it. `lock_auto_gain()` fixes the gain and exposure it reached. On a
camera without the feature the reads answer `OFF`, and turning it on is
refused `CameraSettingUnsupportedError`. A channel stored with `auto_gain`
(`set_channel_settings(..., auto_gain=True)`) is armed from the settings: its
target `auto_gain.target_fraction.<transmitted|fluorescence>`
and its exposure ceiling `auto_gain.max_exposure_ms.<transmitted|fluorescence>`
for its kind of light, and `auto_gain.min_gain_db` and `auto_gain.max_gain_db`,
each written by path with `set_setting`
([Settings](../api-reference.md#settings)). Luminescence offers no auto-gain:
its `channel_settings` read gives `auto_gain` None, and a write of it is
refused `'not_offered'`.
Fluorescence ships aimed at 0.1 of
full scale, transmitted light at 0.3: the loop drives the
frame's mean to the target, and a sparse fluorescence field (beads) reaches a
brighter mean only with its bright objects clipped. Its kind of light also sets the
axis the loop moves first (`AutoGainSettings.profile`): transmitted light
exposure first (`AutoGainProfile.MINIMIZE_GAIN`); fluorescence
gain first (`MINIMIZE_EXPOSURE`), so the light is on for the
shortest time, exposure growing past the channel's 1 ms floor only once gain
is at `max_gain_db`. Settings built by hand keep `MINIMIZE_GAIN` unless they
name a profile. While the shown channel is on
auto-gain, the camera takes a write to them at once when no activity holds the
scope; during a home the write is refused (`'scope_held'`).

```python
from lumascope import AutoGainSettings, CameraAutoMode

scope.camera.set_auto_gain(
    CameraAutoMode.CONTINUOUS,
    AutoGainSettings(target_brightness=0.3, min_gain_db=0.0, max_gain_db=20.0),
)
lock = scope.camera.lock_auto_gain()
scope.camera.set_auto_gain(CameraAutoMode.OFF)
```

**Black level.** `set_black_level(level)` writes the camera's black level,
`read_black_level()` reads it fresh, and `read_black_level_range()` answers its
range. Every saved file records it. It is in the camera's own units and is not
kept: the camera goes back to its default at the next connect. A camera whose
black level is fixed (a Classic's) reads it and refuses the write
(`CameraSettingUnsupportedError`, `'black_level_unsupported'`);
`scope.capabilities.camera_supports_black_level` says which. What a camera
offers is its scope's capabilities (`scope.capabilities`:
`camera_supports_auto_gain`, `camera_binning_sizes` and the rest): a Classic's
camera offers binning 1 alone and no auto-gain, an IDS camera no hardware
auto-gain, and the fluorescence channels are the unit's own
(`scope.channel_identity`).

**The camera's modes.** `set_high_conversion_gain(enabled)` lowers the
sensor's read-noise floor at the cost of dynamic range, and
`set_line_noise_reduction(enabled)` turns the camera's line-noise filter on;
each is saved once the camera took it, and turning it on for a camera without
the mode is refused `CameraSettingUnsupportedError`
(`'high_conversion_gain_unsupported'`, `'line_noise_reduction_unsupported'`).
The camera's last known state is a read with no call to the camera:
`high_conversion_gain`, `line_noise_reduction`, `black_level`,
`auto_exposure` and `pixel_format` (the format `set_image_mode` chose, such as
`'Mono12'`), each None when unknown. `read_pixel_format()` asks the camera.

**Geometry and image mode.** `set_binning(binning)` answers the binning the
camera holds, and `set_frame_size(width, height)` the `FrameSize` it delivers;
after a binning, `frame_size` reads the frame.
A side below `camera_limits.min_frame` (the smallest frame the camera
delivers, 2 x 2 on every camera) is set at that limit and reported
(`'value_clamped'`). So is a side above the largest frame at the binning in
effect (`camera_limits.max_frame`, the unbinned maximum, divided by the
binning). The frame is floored to even sides, and a side of 0 or below is
refused `'out_of_range'`.
`frame_at_binning(binning)` answers the `FrameSize` `set_binning(binning)` will ask
for, without applying it. `set_image_mode(mode)` chooses the
`ImageMode`: 8-bit, or full depth, scientific, scaled or false-color. How many
bits a frame keeps in a full-depth mode is
`scope.capabilities.camera_full_depth_bits`: 12 on a camera whose full-depth
modes take a 12-bit format, 8 on a Classic. A 2x2 image is about four times
as bright as a 1x1 at the same light, exposure and gain, on every camera that
bins. Where the camera adds the four pixels itself (a Basler), the sum clips at
the depth's full scale; where its sensor averages them (an IDS U3-34L),
LumaViewPro multiplies the average to the sum, and a full-depth frame keeps
values past one pixel's full scale: 14 bits, shown white at 12
(`Frame.significant_bits`, `Frame.white_bits`). A camera that
lacks a binning factor or a feature refuses it `CameraSettingUnsupportedError`.
`session.set_scale_bar_enabled(True)` draws the scale bar on captured images,
and `session.scale_bar_enabled` reads it. A window that shows the bar on its
live picture uploads `scope.imaging.pixels_with_scale_bar(frame)` in place of
`frame.image`: the same bar a capture of that frame carries, or the frame's
own pixels when the bar is off or no objective is known. A change of the
binning, frame size, image mode or scale bar is refused (`'scope_held'`)
while a run, a recording, a home or a diagnostic holds the scope, each
capturing under the setting it started with.

```python
from lumascope import ImageMode

print(scope.camera.set_binning(2))       # 2, the binning held; scope.camera.frame_size the frame
print(scope.camera.set_frame_size(960, 600))
scope.camera.set_binning(1)
scope.camera.set_image_mode(ImageMode.EIGHT_BIT)
```

A gain or exposure changed while a run, a diagnostic or a home holds the
scope is refused (`'scope_held'`); a recording leaves them open, refusing
only what would falsify its frames
([The holders](concepts.md#the-holders) has the whole list).

**Streaming.** The camera streams from bring-up on. `scope.imaging.disable_streaming()`
stops its feed, raising `CameraStreamStopFailedError` when the camera does not
take the stop, and `enable_streaming()` starts it again. `read_streaming()`
answers which, and raises `CameraReadFailedError` when the camera does not
answer. The session's `status` then carries `camera_streaming` as `null`. While the feed is stopped, a still
(`session.capture_still`), a saved still (`manual_capture.start_save_still`) and
every run's start, autofocus included, are refused (`'camera_not_streaming'`)
until `enable_streaming()`; a move is not. The camera's other members, the
frame rate it reports (`read_frame_rate_fps`) among them, are in the
[reference](../api-reference.md#CameraAPI).
