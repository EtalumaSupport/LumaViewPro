# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Capability gating has one store: the drivers.

"Does this scope have focus / XY / turret?" used to be answered twice --
once from `scope.capabilities` (derived from the motion driver) and once
from `data/scopes.json` keyed by `settings['microscope']`, which a user
edits in Advanced Settings while the app runs. The UI gated on the
second. Selecting a model the hardware was not therefore produced an XY
stage control on a scope with no stage, and a protocol then imaged one
physical position while labelling every file with a different well.

These tests pin the single store: the UI asks the drivers, and the
drivers answer from the hardware that is actually attached.
"""

import ast

from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
from _lumascope.modules.channel_record import UNRESOLVED
from _lumascope.modules.scope_capabilities import ScopeCapabilities
from tests.ast_seams import REPO_ROOT, Words, gui_files, gui_modules
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS


# The scopes.json keys that duplicate a driver-derived capability. `Layers`
# is deliberately absent: no capability describes which illumination
# modalities a scope exposes, so that gating legitimately still reads the
# config file.
DUPLICATED_FLAGS = Words({'XYStage', 'Turret', 'Focus'})


def _reads_a_duplicated_flag(node: ast.AST) -> bool:
    """``model['XYStage']`` or ``model.get('XYStage')``, whatever the model is called."""
    if isinstance(node, ast.Subscript):
        key = node.slice
    elif isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'get' and node.args:
        key = node.args[0]
    else:
        return False
    return isinstance(key, ast.Constant) and key.value in DUPLICATED_FLAGS


def _caps_for(motion):
    return ScopeCapabilities.from_drivers(
        motion=motion,
        led=NullLEDBoard(),
        camera=None,
        channel_identity=UNRESOLVED,
        scope_models={},
        timing_record=None,
    )


class TestUiGatesOnTheDriver:
    """The UI reads capabilities; it must not re-derive them from the
    configured scope model."""

    def test_scope_ui_apply_path_reads_no_model_keyed_capability(self):
        tree = ast.parse((REPO_ROOT / 'ui' / 'microscope_settings.py').read_text())
        func = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == 'set_ui_features_for_scope'
        )
        src = ast.unparse(func)
        for flag in DUPLICATED_FLAGS:
            assert f"'{flag}'" not in src, (
                f"set_ui_features_for_scope reads scopes.json '{flag}'; the scope "
                'model is user-editable at runtime, so gating on it lets the UI '
                'advertise hardware the driver does not have. Read '
                'scope.capabilities instead.'
            )
        assert 'capabilities' in src, (
            'set_ui_features_for_scope must gate the controls on scope.capabilities'
        )

    def test_no_ui_file_gates_on_a_model_keyed_capability(self):
        # Pass 2/3 of the cluster: the same shape lived in protocol_settings
        # (labware validation) and, as a mirror, in stage and the session.
        offenders = [
            f'{path}:{node.lineno}: {ast.unparse(node)}'
            for path, tree in gui_modules()
            for node in ast.walk(tree)
            if _reads_a_duplicated_flag(node)
        ]
        assert not offenders, f'gates on a scopes.json flag; ask the drivers: {offenders}'

    def test_the_flag_read_is_seen_in_each_form(self):
        source = "scope_config['Turret']\nmodels[model].get('XYStage')\nlabel('Focus')\n"
        seen = [n.lineno for n in ast.walk(ast.parse(source)) if _reads_a_duplicated_flag(n)]
        assert sorted(seen) == [1, 2]

    def test_the_stale_capability_mirrors_are_gone(self):
        # Each was a copy of the XY fact written from the scope model. A
        # mirror needing manual sync is how the wrong value reached the
        # crosshair; deriving at read makes the stale state unconstructible.
        offenders = [
            f'{rel}: {mirror}'
            for rel in gui_files()
            for mirror in ('set_xy_stage_capability', 'self._has_xy_stage')
            if mirror in (REPO_ROOT / rel).read_text()
        ]
        assert not offenders, f'a copy of the XY fact kept in the GUI: {offenders}'
        session_src = (REPO_ROOT / 'src/_lumascope/modules' / 'scope_session.py').read_text()
        assert 'xystage_configured' not in session_src


class TestCapabilitiesComeFromTheHardware:
    def test_stage_less_scope_reports_no_xy(self):
        caps = _caps_for(
            SimulatedMotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, model='Lumi')
        )
        assert caps.has_focus is True
        assert caps.has_xy_stage is False
        assert caps.has_turret is False

    def test_full_scope_reports_every_axis(self):
        caps = _caps_for(
            SimulatedMotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, model='LS850T')
        )
        assert caps.has_focus is True
        assert caps.has_xy_stage is True
        assert caps.has_turret is True

    def test_disconnected_scope_offers_nothing(self):
        # Ruled 2026-08-27: with no motion board the app shows no motion
        # controls at all. Controls that drive nothing are the defect this
        # work removes, so an empty surface here is the honest answer and
        # must not be "restored" later as a bug fix.
        caps = _caps_for(NullMotionBoard())
        assert caps.axes == ()
        assert caps.has_focus is False
        assert caps.has_xy_stage is False
        assert caps.has_turret is False
