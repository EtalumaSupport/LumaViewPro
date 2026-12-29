# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Camera P33: a scope saved at 2x2 comes up at 2x2, as bright, and 1x1 and back keep each level.

An averaging camera's 2x2 is multiplied to its sum by a factor the driver
reads at each stream start, so a bring-up on a saved 2x2 and every later
change of the binning each read it anew. Two sessions, each a whole
bring-up, on a copy of this installation's `data` folder, whose settings
file is the one saved to:

1. the light is found at 1x1 (1x1 signal between a 32nd and an eighth of full
   scale, 12-bit), 1x1 and 2x2 are read, and the session closes at 2x2,
   which saves it;
2. a new session comes up from the saved file: it must hold 2x2. The same
   exposure, gain and current are set, and 2x2, 1x1 and 2x2 are read.

Each 2x2 level must be within TOLERANCE of the first session's, the 1x1's
likewise, and 2x2 near 4 times 1x1.

    python tests/capability/camera_p33_a_scope_saved_at_2x2_comes_up_as_bright.py
    python tests/capability/camera_p33_a_scope_saved_at_2x2_comes_up_as_bright.py --hardware

Brightfield is lit for its stills; the stage homes at each bring-up. The
installation's own settings file is not written. The objective is as it
stands: a ratio does not depend on it.
"""

import contextlib
import json
import pathlib
import shutil
import sys
import traceback

from binning_light import light_between, signal_at
from harness import (
    HARDWARE,
    REPO,
    check,
    figure,
    hardware_session,
    make_session,
    probe_dir,
    report,
)
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession

TOLERANCE = 0.1


@contextlib.contextmanager
def _session(installation, first):
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA, Board.LED), installation=installation) as (
            session,
            _runner,
        ):
            yield session
        return
    file = ScopeSession.user_settings_file(str(installation))
    if first:
        session, _live = make_session('camera_p33', home=True, settings_file=file)
    else:
        session = ScopeSession.create(
            ScopeSession.load_user_settings(str(installation)),
            installation_path=str(installation),
            simulate=True,
            settings_file=file,
        )
    try:
        yield session
    finally:
        session.shutdown()


def _near(name, level, reference):
    off = abs(level['signal'] - reference['signal']) / reference['signal']
    check(f'{name} within {TOLERANCE:.0%}', off <= TOLERANCE, f'{level} against {reference}')


def _measure(installation):
    with _session(installation, first=True) as session:
        camera = session.scope.camera
        camera.set_image_mode(ImageMode.SCIENTIFIC)
        camera.set_binning(1)
        illumination_ma, one = light_between(session, 1 / 32, 1 / 8)
        if not check(
            'the 1x1 signal is between a 32nd and an eighth of full scale',
            1 / 32 <= one['signal'] / one['full_scale'] <= 1 / 8,
            str(one),
        ):
            return
        exposure_ms, gain_db = camera.read_exposure_ms(), camera.read_gain_db()
        figure('light: mA, exposure ms, gain dB', (illumination_ma, exposure_ms, gain_db))
        camera.set_binning(2)
        two = signal_at(session.scope, 2, illumination_ma)
    figure('1x1', one)
    figure('2x2', two)
    ratio = two['signal'] / one['signal']
    figure('2x2 over 1x1', round(ratio, 3))
    check('2x2 is near 4 times 1x1', 3.5 <= ratio <= 4.3, f'{ratio:.3f}')

    saved = json.loads(
        pathlib.Path(ScopeSession.user_settings_file(str(installation))).read_text('utf-8')
    )
    check('the close saved 2x2', saved['binning']['size'] == '2x2', str(saved['binning']))

    with _session(installation, first=False) as session:
        camera = session.scope.camera
        check('the scope came up at 2x2', camera.read_binning() == 2, str(camera.read_binning()))
        figure('image mode at bring-up', str(camera.image_mode))
        camera.set_gain_db(gain_db)
        camera.set_exposure_ms(exposure_ms)
        _near('2x2 as it came up', signal_at(session.scope, 2, illumination_ma), two)
        camera.set_binning(1)
        _near('1x1 after it', signal_at(session.scope, 1, illumination_ma), one)
        camera.set_binning(2)
        _near('2x2 again', signal_at(session.scope, 2, illumination_ma), two)


def main():
    installation = probe_dir('installation')
    shutil.copytree(REPO / 'data', installation / 'data')
    _measure(installation)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
