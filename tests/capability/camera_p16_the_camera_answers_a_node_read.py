"""Camera P16: a camera answers a read of its own named settings, idle and while it grabs.

`scope.diagnostics.read_camera_node` reads one GenICam node by the camera's
own name. It was proven on the simulator and on Basler's emulator, which
holds none of a body's own nodes; this probe reads them on the body. The
names read are the family's, chosen by the node maps the camera declares
(`camera_node_maps`): a Basler offers the instant camera's maps, an IDS the
data stream's.

A Basler (daA3840, a2A3536):

- `BslChunkTimestampSelector` answers `FrameStart` (the 2026-11-03 read);
- `DeviceTemperature` answers a value with its unit;
- `NumQueuedBuffers` on the `instant_camera` map answers a count;
- a name the camera has no node for answers None;
- the two tick-rate names, `TimestampTickFrequency` and
  `GevTimestampTickFrequency`, answer or are absent (a USB body is expected
  to have the first only);
- `BslEffectiveExposureTime` and `BslResultingAcquisitionFrameRate`, which
  may hold no value while the camera is idle (`CameraNodeNotReadableError`).

An IDS (U3-34L):

- `ExposureTime` answers a value with its unit (the body has no
  `DeviceTemperature`);
- `PixelFormat`, an enumeration, answers its entry's name;
- a name the camera has no node for answers None;
- `HighConversionGain` answers a boolean on a camera whose bring-up probe
  found the mode (`capabilities.camera_supports_high_conversion_gain`), and
  is absent on one without it (on 4110032410 absent on 3.93, a boolean on
  3.95 and 4.0);
- the two other names a conversion-gain switch goes by,
  `GainConversionMode` and `ConversionGain`, answer or are absent (absent
  on 3.93 and 3.95, 2026-11-30);
- `StreamDeliveredFrameCount` on the `stream` map answers or is absent.

Each read is made idle, then again while live view grabs, which shows whether
a read during a grab is safe: the grab keeps delivering frames across the
reads. Each answer, or the refusal it met, is recorded as a figure.

    python tests/capability/camera_p16_the_camera_answers_a_node_read.py             # simulator
    python tests/capability/camera_p16_the_camera_answers_a_node_read.py --hardware  # a Basler or IDS camera

On the simulator the camera has no named settings, so every read is refused
`camera_node_unsupported` and nothing reaches the camera: the refusal is the
probe's check there. On hardware nothing is lit, nothing is saved and the
stage does not move beyond the bring-up home.
"""

import sys
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules.scope_parts import Board

from _lumascope.modules.exceptions import CameraNodeNotReadableError, CameraSettingUnsupportedError

# What a read must answer: a literal, or one of the kinds `_meets` knows.
# None records the answer as a figure and checks nothing: whether the node
# is there is the finding.
FRAME_START = {'value': 'FrameStart', 'unit': ''}
NUMBER_WITH_UNIT = 'a number with its unit'
COUNT = 'a count'
BOOLEAN = 'a boolean'
ENTRY = "an enumeration entry's name"
ABSENT = 'None, no such node'

# (name, node map, what it must answer), read idle and while grabbing.
BASLER_READS = (
    ('BslChunkTimestampSelector', 'device', FRAME_START),
    ('DeviceTemperature', 'device', NUMBER_WITH_UNIT),
    ('NumQueuedBuffers', 'instant_camera', COUNT),
    ('ZZZNoSuchNode', 'device', ABSENT),
    ('TimestampTickFrequency', 'device', None),
    ('GevTimestampTickFrequency', 'device', None),
    ('BslEffectiveExposureTime', 'device', None),
    ('BslResultingAcquisitionFrameRate', 'device', None),
)
IDS_READS = (
    # A U3-34L has no DeviceTemperature node (3.93 and 3.95, 2026-11-30);
    # every connect writes ExposureTime, so the body has it.
    ('ExposureTime', 'device', NUMBER_WITH_UNIT),
    ('PixelFormat', 'device', ENTRY),
    ('ZZZNoSuchNode', 'device', ABSENT),
    # What HighConversionGain must answer is the bring-up probe's
    # (`_reads_for`): a boolean where the camera has the mode, else absent.
    ('HighConversionGain', 'device', BOOLEAN),
    ('GainConversionMode', 'device', None),
    ('ConversionGain', 'device', None),
    ('StreamDeliveredFrameCount', 'stream', None),
)
# The family's reads, by a node map it declares, in order: a Basler declares
# a `stream` map too, so the instant camera's is asked first.
READS_BY_MAP = (('instant_camera', BASLER_READS), ('stream', IDS_READS))
# How long the grab runs before its reads, so frames are flowing.
GRAB_WARMUP_S = 2.0


def _reads_for(capabilities):
    """The read table of the first family whose node map the camera declares.

    An IDS's `HighConversionGain` must answer as its bring-up probe found
    it: a boolean where the camera has the mode, absent where it has none.
    """
    node_maps = capabilities.camera_node_maps
    tables = [reads for node_map, reads in READS_BY_MAP if node_map in node_maps]
    check(
        'the camera declares a node map of a family this probe reads', bool(tables), str(node_maps)
    )
    if not tables:
        return ()
    if tables[0] is not IDS_READS:
        return tables[0]
    has_mode = capabilities.camera_supports_high_conversion_gain
    figure('supports.conversion_gain_mode', has_mode)
    # A probe that failed at bring-up (None) says neither: P15 fails it,
    # and here the read is recorded unchecked.
    want_by_probe = {True: BOOLEAN, False: ABSENT, None: None}[has_mode]
    return tuple(
        (name, node_map, want_by_probe if name == 'HighConversionGain' else want)
        for name, node_map, want in IDS_READS
    )


def _read_all(diagnostics, reads, when):
    """Every entry of `reads` read once, its answer or refusal recorded under `when`."""
    answers = {}
    for name, node_map, _want in reads:
        t0 = time.monotonic()
        try:
            got = diagnostics.read_camera_node(name, node_map)
            answer = None if got is None else {'value': got.value, 'unit': got.unit}
        except CameraNodeNotReadableError as ex:
            answer = {'not_readable_now': str(ex)}
        answers[name] = answer
        figure(
            f'{when}: {node_map}.{name}',
            {'answer': answer, 'ms': round((time.monotonic() - t0) * 1e3, 2)},
        )
    return answers


def _meets(answer, want):
    if want is ABSENT:
        return answer is None
    if answer is None or 'value' not in answer:
        return False
    value = answer['value']
    if want is NUMBER_WITH_UNIT:
        return isinstance(value, float) and answer['unit'] != ''
    if want is BOOLEAN:
        return isinstance(value, bool)
    if want is COUNT:
        return isinstance(value, int) and not isinstance(value, bool)
    if want is ENTRY:
        return isinstance(value, str) and value != ''
    return answer == want


def _check_answers(answers, reads, when):
    for name, _node_map, want in reads:
        if want is None:
            continue
        check(
            f'{when}: {name} answers {want}',
            _meets(answers[name], want),
            str(answers[name]),
        )


def _frames_delivered(imaging):
    return imaging.delivered_rate


def _probe(session):
    scope = session.scope
    figure(
        'camera',
        {
            'model': scope.capabilities.camera_model,
            'node_maps': scope.capabilities.camera_node_maps,
        },
    )
    if not HARDWARE:
        try:
            scope.diagnostics.read_camera_node('Gain')
            check('the simulated camera refuses a node read', False, 'it answered')
        except CameraSettingUnsupportedError as ex:
            check(
                'the simulated camera refuses a node read',
                ex.reason == 'camera_node_unsupported',
                ex.reason,
            )
        return

    imaging = scope.imaging
    if imaging.read_streaming():
        imaging.disable_streaming()
    check('idle: the camera is not grabbing', not imaging.read_streaming())
    reads = _reads_for(scope.capabilities)
    _check_answers(_read_all(scope.diagnostics, reads, 'idle'), reads, 'idle')

    imaging.enable_streaming()
    try:
        time.sleep(GRAB_WARMUP_S)
        figure('grabbing: delivered rate before the reads', str(_frames_delivered(imaging)))
        _check_answers(_read_all(scope.diagnostics, reads, 'grabbing'), reads, 'grabbing')
        check('grabbing: the camera still grabs after the reads', imaging.read_streaming())
        time.sleep(GRAB_WARMUP_S)
        figure('grabbing: delivered rate after the reads', str(_frames_delivered(imaging)))
    finally:
        imaging.disable_streaming()


def main():
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA,)) as (session, _runner):
            _probe(session)
        return
    session, _live = make_session('probe_node_read')
    try:
        _probe(session)
    finally:
        session.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
