# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""On a scope with no XY stage and no focus axis, the window leaves out what it cannot do, as Kivy's.

Kivy's ``set_tiling_control_visibility`` hides the tiling row and puts its
picker on 1x1, so New makes untiled steps; its labware picker is hidden
with the stage, and the focus row, the Z-Stacking rows and Autofocus All
Steps with the focus axis. Each is judged once, as the section is built.
Post Processing still offers Stitch, which stitches tiles another scope
took.

The scope is an LS620, which has neither. The module enters an
installation at import, so it runs in a pytest process of its own, started
by ``test_protocol_no_stage``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS620', prefix='lvp_qt_no_stage_')
testing.enter(_INSTALLATION)

from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QWidget  # noqa: E402

from qt.tests.in_process import panel_context  # noqa: E402


def test_a_scope_with_no_stage_and_no_focus_offers_no_tiling_labware_or_focus_rows():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from qt.panels.protocol import ProtocolPanel

    try:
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
    finally:
        _INSTALLATION.remove()
