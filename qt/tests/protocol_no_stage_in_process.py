# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""On a scope with no XY stage and no focus axis, the window leaves out what it cannot do, as Kivy's.

Kivy's ``set_tiling_control_visibility`` hides the tiling row and puts its
picker on 1x1, so New makes untiled steps; its labware picker is hidden
with the stage, and the focus row, the Z-Stacking rows and Autofocus All
Steps with the focus axis. Each is judged once, as the section is built.
Post Processing still offers Stitch, which stitches tiles another scope
took. The plate map draws the default travel's outline, as Kivy's. STOP
shows with the camera row on every scope that can run a protocol, grayed
while there is nothing to stop.

The scope is an LS620, which has neither. The module enters an
installation at import, so it runs in a pytest process of its own, started
by ``test_protocol_no_stage``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS620', prefix='lvp_qt_no_stage_')
testing.enter(_INSTALLATION)

from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QWidget  # noqa: E402

from qt.tests.in_process import panel_context  # noqa: E402


def teardown_module():
    _INSTALLATION.remove()


def test_a_scope_with_no_stage_and_no_focus_offers_no_tiling_labware_or_focus_rows():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from qt.panels.protocol import ProtocolPanel

    with testing.isolated_session(_INSTALLATION) as session:
        capabilities = session.scope.capabilities
        assert not capabilities.has_xy_stage and not capabilities.has_focus
        panel = ProtocolPanel(panel_context(session))
        [section] = panel.sections()
        page = QWidget()
        section.widget.setParent(page)
        section.footer.setParent(page)
        page.show()
        app.processEvents()

        def shown_words(holder) -> list[str]:
            return [
                w.text()
                for w in [*holder.findChildren(QLabel), *holder.findChildren(QAbstractButton)]
                if w.isVisibleTo(holder) and w.text()
            ]

        words = shown_words(section.widget)
        # Disable image saving too: it is engineering mode's alone.
        for absent in (
            'Tiling',
            'Focus',
            'Z-Stacking',
            'Enable Z-Stack',
            'Disable image saving',
        ):
            assert absent not in words
        assert not panel.labware.isVisibleTo(section.widget)
        assert panel.tiling.currentText() == '1x1'
        assert 'Autofocus All Steps' not in shown_words(section.footer)
        assert 'Run One Scan' in shown_words(section.footer)
        panel.close_panel()
        page.close()

        # Post Processing offers Stitch on a stage-less scope, as Kivy's:
        # the tiles may be another scope's.
        from qt.panels.post_processing import PostProcessingPanel

        post = PostProcessingPanel(panel_context(session))
        titles = [section.title for section in post.tools.sections]
        assert titles == [
            'Create Video',
            'Stitch',
            'Composite Generation',
            'Z-Projection',
            'Quick Enhance',
            'Object Analysis',
        ]
        post.close_panel()


def test_the_plate_map_draws_the_default_travel_with_no_stage_as_kivy():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.common_utils import DEFAULT_STAGE_TRAVEL_UM
    from qt.panels.motion_stage_map import StageMap

    with testing.isolated_session(_INSTALLATION) as session:
        scope = session.scope
        plate = scope.labware(session.labware_id)
        one = scope.runtime_state.stage_to_plate(0.0, 0.0)
        other = scope.runtime_state.stage_to_plate(
            DEFAULT_STAGE_TRAVEL_UM['x'], DEFAULT_STAGE_TRAVEL_UM['y']
        )
        x_band = sorted((one.x_mm, other.x_mm))
        y_band = sorted((one.y_mm, other.y_mm))
        width, height = 600, 400
        stage_map = StageMap(session, protocol=lambda: None)
        stage_map.resize(width, height)
        stage_map.show()
        app.processEvents()
        picture = stage_map.grab().toImage()

        def drawn_at(x_mm: float, y_mm: float):
            return picture.pixelColor(
                round(x_mm / plate.width_mm * width), round(y_mm / plate.height_mm * height)
            ).getRgb()

        # Points clear of the plate's edge and its wells: one inside the
        # travel's outline, one in the plate's margin outside it.
        inside = drawn_at(x_band[0] + 5.0, y_band[0] + 5.0)
        outside = drawn_at(x_band[0] / 2, y_band[0] + 5.0)
        assert x_band[0] > 1.0
        assert inside != outside, (inside, outside)
        stage_map.close()


def test_stop_shows_with_the_camera_row_on_a_scope_with_no_motors():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from qt.panels.capture import CapturePanel

    with testing.isolated_session(_INSTALLATION) as session:
        capabilities = session.scope.capabilities
        assert not (capabilities.has_xy_stage or capabilities.has_focus or capabilities.has_turret)
        panel = CapturePanel(panel_context(session))
        panel.show()
        app.processEvents()
        [stop] = [b for b in panel.findChildren(QAbstractButton) if b.text() == 'STOP']
        assert not session.something_to_stop
        assert stop.isVisibleTo(panel)
        assert not stop.isEnabled()
        panel.close_panel()
