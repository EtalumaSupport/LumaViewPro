# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every panel the Qt window builds, one line each: ``'qt.panels.<module>:<Class>'``.

A panel's module is imported when the window is fitted over the session,
before the start has finished: a panel whose import or construction raises
is a start that failed, and the application ends through the crash hook
with the traceback in the log, as the Kivy host ends on a raise in its
build. Add your panel's line directly above the marker line, and nothing
else.
"""

PANELS: list[str] = [
    'qt.panels.session_info:SessionInfoPanel',
    'qt.panels.capture:CapturePanel',
    'qt.panels.illumination:IlluminationPanel',
    'qt.panels.motion:MotionPanel',
    'qt.panels.post_processing:PostProcessingPanel',
    'qt.panels.post_processing_cell_count:CellCountPanel',
    'qt.panels.settings:MicroscopeSettingsPanel',
    'qt.panels.protocol:ProtocolPanel',
    # -- add one line per panel above this marker --
]
