"""Camera P15: high conversion gain and line-noise reduction store and apply, on and off.

Each toggle's member (``CameraAPI.set_high_conversion_gain``,
``set_line_noise_reduction``) writes the camera and, once the camera took
it, saves the setting; the camera's held state (``high_conversion_gain``,
``line_noise_reduction``) and the session's stored setting then agree. No
driver reads either back, so on the camera the write's acceptance is the
read, and for conversion gain its effect too: a still at the same light is
brighter with high conversion gain on. The two stills are 8-bit and taken
as the camera is set, at an exposure that puts the low-gain still near 32
of 255, so the high-gain still lands under the ceiling and the ratio
between them is the mode's, not the clip's (on 2026-12-07 a U3-34L at its
stored exposure read 132.59 and 254.92); the exposure is then put back.
Each toggle is also turned on and off once while live view grabs, as the
GUI's toggle may be. Each toggle ends as it began.

On a camera with high conversion gain, two more facts are read (the
camera comparison plan's V6): the gain and exposure range
(``setting_limits``, re-read after the toggle) with the mode off and on;
and whether the mode survives the two readout writes a person makes, an
image mode (pixel format) and a binning. For each, the mode is turned on,
the write made, and the camera's own node read back
(``read_camera_node('HighConversionGain')``) beside the API's held state:
a camera that drops the mode while the API holds it on is the finding.
The image mode, binning and mode are put back after.

On a camera without a mode (the capability probe found no node: the
simulated camera, and the LS850T's daA3840-45um, which has neither), on is
refused with its reason and nothing is sent, and off is its state.

    python tests/capability/camera_p15_the_camera_toggles_store_and_apply.py
    python tests/capability/camera_p15_the_camera_toggles_store_and_apply.py --hardware

The settings are written on the session in memory; the installation's
current.json is left as it was, which ``hardware_session()`` checks.
"""

import argparse
import sys

import harness
from _lumascope.modules.exceptions import LumascopeError
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.scope_parts import Board
from harness import HARDWARE, check, figure, hardware_session, headless_session, probe_dir, report


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--layer', default='BF')
    return parser.parse_args()


# Where the low-gain still is put, and the 8-bit level the high-gain still
# must stay under for its mean to be a measure and not a clip.
LOW_TARGET = 32.0
CEILING = 250.0


def _toggle(session, name, setter, held, stored_path):
    camera = session.scope.camera
    start = session.settings_snapshot['camera'][stored_path]
    figure(f'{name}.stored_at_start', start)
    for enabled in (True, False, True, False):
        setter(enabled)
        stored = session.settings_snapshot['camera'][stored_path]
        check(
            f'{name}: {"on" if enabled else "off"} is held and stored',
            getattr(camera, held) is enabled and stored is enabled,
            f'held {getattr(camera, held)!r}, stored {stored!r}',
        )
    setter(bool(start))


def _toggle_while_live(session, name, setter, held, stored_path):
    """On and off once while live view grabs: held and stored, and the grab goes on.

    The grab is left as it was found: a hardware session comes up grabbing,
    and the stills after this need the grab running.
    """
    imaging = session.scope.imaging
    camera = session.scope.camera
    was_grabbing = imaging.read_streaming()
    if not was_grabbing:
        imaging.enable_streaming()
    try:
        for enabled in (True, False):
            state = 'on' if enabled else 'off'
            try:
                setter(enabled)
            except LumascopeError as refused:
                check(
                    f'{name}: {state} while live view grabs is held and stored',
                    False,
                    f'refused: {getattr(refused, "reason", None)}: {refused}',
                )
                continue
            stored = session.settings_snapshot['camera'][stored_path]
            check(
                f'{name}: {state} while live view grabs is held and stored',
                getattr(camera, held) is enabled and stored is enabled,
                f'held {getattr(camera, held)!r}, stored {stored!r}',
            )
        check(f'{name}: live view still grabs after the toggles', imaging.read_streaming())
    finally:
        if not was_grabbing:
            imaging.disable_streaming()


def _conversion_gain_brightens(session):
    """Two 8-bit stills, low and high conversion gain, the low one near LOW_TARGET."""
    camera = session.scope.camera
    camera.set_high_conversion_gain(False)
    start_ms = camera.read_exposure_ms()
    at_start = _mean(session)
    figure('still_mean.low_conversion_gain_at_stored_exposure', round(at_start, 2))
    check('the low conversion gain still is not black', at_start > 1.0, f'{at_start:.2f}')
    if at_start <= 1.0:
        return
    try:
        exposure = camera.set_exposure_ms(start_ms * LOW_TARGET / at_start)
        figure('exposure_ms', {'stored': start_ms, 'measured_at': exposure})
        low = _mean(session)
        camera.set_high_conversion_gain(True)
        high = _mean(session)
        camera.set_high_conversion_gain(False)
    finally:
        camera.set_exposure_ms(start_ms)
    figure('still_mean.low_conversion_gain', round(low, 2))
    figure('still_mean.high_conversion_gain', round(high, 2))
    figure('still_mean.high_over_low', round(high / low, 3) if low else None)
    check(
        'a still is brighter with high conversion gain on',
        high > low * 1.1,
        f'{low:.2f} -> {high:.2f}',
    )
    check(
        'the high conversion gain still is under the ceiling, so the ratio is measured',
        high < CEILING,
        f'{high:.2f} against {CEILING}',
    )


def _range(camera):
    limits = camera.setting_limits
    return {
        'min_gain_db': limits.min_gain_db,
        'max_gain_db': limits.max_gain_db,
        'max_analog_gain_db': limits.max_analog_gain_db,
        'min_exposure_ms': limits.min_exposure_ms,
        'max_exposure_ms': limits.max_exposure_ms,
    }


def _conversion_gain_range(session):
    """The gain and exposure range with high conversion gain off, then on."""
    camera = session.scope.camera
    ranges = {}
    for enabled in (False, True):
        camera.set_high_conversion_gain(enabled)
        ranges['on' if enabled else 'off'] = _range(camera)
    camera.set_high_conversion_gain(False)
    figure('setting_limits_by_conversion_gain', ranges)
    check(
        'the gain range is read with high conversion gain off and on',
        all(r['min_gain_db'] is not None and r['max_gain_db'] is not None for r in ranges.values()),
        str(ranges),
    )


def _conversion_gain_survives(session, label, write):
    """On, then ``write``: the camera's own node and the API's held state, both still on."""
    camera = session.scope.camera
    camera.set_high_conversion_gain(True)
    try:
        write()
    except LumascopeError as refused:
        check(
            f'high conversion gain survives a {label} write',
            False,
            f'the write was refused: {getattr(refused, "reason", None)}: {refused}',
        )
        return
    node = session.scope.diagnostics.read_camera_node('HighConversionGain')
    on_camera = None if node is None else node.value
    figure(
        f'after_a_{label.replace(" ", "_")}_write',
        {
            'camera_node': on_camera,
            'api_held': camera.high_conversion_gain,
            'range_um': _range(camera),
        },
    )
    check(
        f'high conversion gain survives a {label} write',
        on_camera is True and camera.high_conversion_gain is True,
        f'camera node {on_camera!r}, API held {camera.high_conversion_gain!r}',
    )


def _conversion_gain_across_the_readout(session):
    """Whether the mode survives an image-mode write and a binning write; all put back."""
    camera = session.scope.camera
    start_mode = camera.image_mode
    start_binning = camera.read_binning()
    other_mode = ImageMode.SCIENTIFIC if start_mode is ImageMode.EIGHT_BIT else ImageMode.EIGHT_BIT
    other_binning = 2 if start_binning == 1 else 1
    figure(
        'readout_writes',
        {
            'image_mode': (str(start_mode), str(other_mode)),
            'binning': (start_binning, other_binning),
        },
    )
    try:
        _conversion_gain_survives(
            session, 'pixel format', lambda: camera.set_image_mode(other_mode)
        )
        _conversion_gain_survives(session, 'binning', lambda: camera.set_binning(other_binning))
    finally:
        camera.set_image_mode(start_mode)
        camera.set_binning(start_binning)
        camera.set_high_conversion_gain(False)


def _absent(session, name, setter, held, reason):
    """A camera without the mode: on is refused with its reason, off is its state."""
    from _lumascope.modules.exceptions import CameraSettingUnsupportedError

    try:
        setter(True)
        check(f'{name}: on is refused on a camera without it', False, 'no raise')
    except CameraSettingUnsupportedError as refused:
        check(
            f'{name}: on is refused on a camera without it',
            refused.reason == reason,
            refused.reason,
        )
    setter(False)
    check(
        f'{name}: off is its state',
        getattr(session.scope.camera, held) is False,
        repr(getattr(session.scope.camera, held)),
    )


def _mean(session):
    """The mean of one 8-bit still taken as the camera is set."""
    return float(session.capture_still(force_to_8bit=True, accept_dark=True).image.mean())


def main():
    args = _arguments()
    live = probe_dir('camera_p15')
    session_cm = (
        hardware_session(needs=(Board.CAMERA,))
        if HARDWARE
        else headless_session(live, acquiring=(args.layer,))
    )
    with session_cm as (session, _runner):
        caps = session.scope.capabilities
        camera = session.scope.camera
        figure('camera', caps.camera_model)
        has_cg = caps.camera_supports_high_conversion_gain
        has_ln = caps.camera_supports_line_noise_reduction
        figure('supports.conversion_gain_mode', has_cg)
        figure('supports.line_noise_reduction', has_ln)
        # A probe that failed at bring-up (None) says neither: it is a failed
        # check, and neither side runs for that toggle.
        check('the conversion gain mode probe answered at bring-up', has_cg is not None)
        check('the line noise reduction probe answered at bring-up', has_ln is not None)
        # Which side each toggle runs is the camera's: a camera with the mode
        # stores and applies it, one without refuses on and keeps off.
        if has_cg:
            _toggle(
                session,
                'high_conversion_gain',
                camera.set_high_conversion_gain,
                'high_conversion_gain',
                'high_conversion_gain',
            )
            _toggle_while_live(
                session,
                'high_conversion_gain',
                camera.set_high_conversion_gain,
                'high_conversion_gain',
                'high_conversion_gain',
            )
            session.show_channel(args.layer)
            _conversion_gain_brightens(session)
            _conversion_gain_range(session)
            _conversion_gain_across_the_readout(session)
        if has_ln:
            _toggle(
                session,
                'line_noise_reduction',
                camera.set_line_noise_reduction,
                'line_noise_reduction',
                'line_noise_reduction',
            )
            _toggle_while_live(
                session,
                'line_noise_reduction',
                camera.set_line_noise_reduction,
                'line_noise_reduction',
                'line_noise_reduction',
            )
        if has_cg is False:
            _absent(
                session,
                'high_conversion_gain',
                camera.set_high_conversion_gain,
                'high_conversion_gain',
                'high_conversion_gain_unsupported',
            )
        if has_ln is False:
            _absent(
                session,
                'line_noise_reduction',
                camera.set_line_noise_reduction,
                'line_noise_reduction',
                'line_noise_reduction_unsupported',
            )
    harness.assert_no_ui()
    sys.exit(report())


if __name__ == '__main__':
    main()
