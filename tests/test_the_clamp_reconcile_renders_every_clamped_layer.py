# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The clamped-layer reconcile re-renders every clamped layer and applies none.

The camera holds one layer. The reconcile once applied each layer whose
stored gain or exposure the attached camera cannot reach, one after another,
so the camera ended on the last of them in catalogue order -- not the layer
on screen, and not the BF that bring-up had just put on it; then it applied
the shown one, a second call for what bring-up had done. The Session clamps
each value as it puts a layer on the camera, so the reconcile only redraws;
another layer reaches the camera, clamped, when it is next shown.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules.channel_record import release_catalog
from _lumascope.modules.scope_session import ShownChannel
from tests.stock_channels import LED0, LED1, LED2


def _reconcile(monkeypatch, *, shown, clamped):
    import ui.image_settings as image_settings

    # a stand-in by design: the subject is the GUI's reconcile, which Kivy
    # keeps out of the test process; the Session's answer of which channels
    # are clamped (clamped_channels) is pinned at the API, in
    # test_a_clamped_layer_setting_is_told_once_at_bring_up.
    context = MagicMock()
    context.session.shown_channel = ShownChannel(shown, lit=False)
    context.session.clamped_channels = tuple(
        layer for layer in release_catalog() if layer in clamped
    )
    monkeypatch.setattr(_app_ctx, 'ctx', context)

    channel_controls = {layer: MagicMock(name=layer) for layer in release_catalog()}
    stand_in = SimpleNamespace(channel_control_lookup=lambda channel: channel_controls[channel])
    image_settings.ImageSettings.reconcile_channels_to_camera_caps(stand_in)
    return channel_controls


def test_every_clamped_layer_is_rendered_and_none_applied(monkeypatch):
    channel_controls = _reconcile(monkeypatch, shown=LED0, clamped={LED0, LED2})

    for layer in (LED0, LED2):
        channel_controls[layer].render_channel_values_from_settings.assert_called_once_with()
    channel_controls[LED1].render_channel_values_from_settings.assert_not_called()
    for channel_control in channel_controls.values():
        channel_control.apply_settings.assert_not_called()


def test_with_no_clamped_layer_shown_nothing_is_applied(monkeypatch):
    channel_controls = _reconcile(monkeypatch, shown='BF', clamped={LED1, LED2})

    for channel_control in channel_controls.values():
        channel_control.apply_settings.assert_not_called()
    channel_controls[LED1].render_channel_values_from_settings.assert_called_once_with()
    channel_controls[LED2].render_channel_values_from_settings.assert_called_once_with()
