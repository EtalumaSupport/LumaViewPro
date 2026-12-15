# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every edit the GUI makes to a protocol is counted, so the count can only fall.

The standing goal is that a new GUI can be written on the API alone. A
protocol edit the GUI makes by calling the ``Protocol`` object's writer
itself -- deleting a step, renaming it, writing a Z, tiling -- is an edit a
second GUI would have to rebuild, with every decision the first one makes
around it. The architecture ratchets do not see these: the ``Protocol`` is a
public object, so a call on it is neither a private reach nor an import, and
two such calls stopped working for a fortnight without a test noticing.

Counted per file and member, from ``ui/`` and ``lumaviewpro.py``:

* a call of a ``Protocol`` writer's name on any receiver but ``self`` or the
  API -- the GUI holds its protocols under several names
  (``self._protocol``, ``protocol``, a run's ``sequence``), while the
  panel's own handlers of the same names (``delete_step``, ``insert_step``)
  are called on ``self``, and the Session's and the protocols API's members
  of the same names (``ctx.session.delete_step``) are the edit made
  through the API;
* an assignment into the frame ``steps()`` returns, which is the protocol's
  live frame, so the write lands with no writer called at all.

The pin is an EQUALITY. A rise is a new edit in the GUI: put it behind the
API instead. A fall is the migration working: lower the pin in the same
commit. Every public ``Protocol`` member is classified writer or not, so a
new member fails here until someone decides which it is.
"""

import ast

from tests import ratchets as _ratchets
from tests.ast_seams import MemberNames, Words, iter_package_modules, parse_module

# Public members of Protocol that change the protocol.
WRITERS = MemberNames(
    'src/_lumascope/modules/protocol.py',
    {
        'adopt_focus_from',
        'apply_focus_all_channel_steps',
        'apply_tiling',
        'apply_zstack_group_focus',
        'apply_zstacking',
        'delete_step',
        'drop_controls_not_offered',
        'hold_steps_to',
        'insert_step',
        'modify_autofocus',
        'modify_autofocus_all_steps',
        'modify_file_name_prefix',
        'modify_labware',
        'modify_name',
        'modify_step',
        'modify_step_z_height',
        'modify_time_params',
        'optimize_step_ordering',
        'record_saved',
        'set_turret_slot',
    },
)

# Public members of Protocol that do not change it: readers, constructors,
# file output, and helpers.
NOT_WRITERS = MemberNames(
    'src/_lumascope/modules/protocol.py',
    {
        'capture_prefix',
        'file_name_prefix',
        'channel_settings',
        'copy_for_execution',
        'create_empty',
        'duration_s',
        'estimate_write_mb',
        'file_path',
        'fingerprint',
        'from_config',
        'from_file',
        'has_saved_channel_settings',
        'has_unsaved_changes',
        'labware_id',
        'nearest_step_index',
        'channel_acquires',
        'new_channel_group_id',
        'num_scans',
        'num_steps',
        'period_s',
        'refuse_unbuildable_zstack',
        'sanitize_step_name',
        'size_advisory',
        'step_list_revision',
        'steps_with_controls_not_offered',
        'step_records',
        'step_row',
        'step_row_at',
        'steps',
        'tiling',
        'to_file',
        'validate_for_run',
        'validate_steps',
        'valid_colors',
        'focus_sweep_step',
    },
)

_STEPS_WRITE = 'steps()[...] ='

# Pinned at the tree that first counted them (fifteen writer calls and one
# write into the live frame), lowered as each edit moved behind the API;
# zero since the schedule and the file name prefix became Session members.
_PIN: dict[tuple[str, str], int] = {}


def _not_self(receiver: ast.expr) -> bool:
    return not (isinstance(receiver, ast.Name) and receiver.id == 'self')


# The receivers that are the API: ``ctx.session``, ``scope.protocols``.
_API_RECEIVERS = Words({'session', 'protocols'})


def _is_api(receiver: ast.expr) -> bool:
    return isinstance(receiver, ast.Attribute) and receiver.attr in _API_RECEIVERS


def _is_steps_call(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'steps'
        and _not_self(node.func.value)
    )


def _edits_in(tree: ast.Module) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in WRITERS
            and _not_self(node.func.value)
            and not _is_api(node.func.value)
        ):
            counts[node.func.attr] = counts.get(node.func.attr, 0) + 1
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                while isinstance(target, (ast.Subscript, ast.Attribute)):
                    target = target.value
                    if _is_steps_call(target):
                        counts[_STEPS_WRITE] = counts.get(_STEPS_WRITE, 0) + 1
                        break
    return counts


def _gui_protocol_edit_counts() -> dict[tuple[str, str], int]:
    modules = list(iter_package_modules(('ui',)))
    modules.append(('lumaviewpro.py', parse_module('lumaviewpro.py')))
    counts = {}
    for path, tree in modules:
        for member, n in _edits_in(tree).items():
            counts[(path, member)] = n
    return counts


def test_every_public_protocol_member_is_classified():
    tree = parse_module('src/_lumascope/modules/protocol.py')
    protocol = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Protocol')
    public = {
        n.name
        for n in protocol.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith('_')
    }
    assert not WRITERS & NOT_WRITERS
    assert public == WRITERS | NOT_WRITERS, (
        f'unclassified: {sorted(public - WRITERS - NOT_WRITERS)}; '
        f'no longer on Protocol: {sorted((WRITERS | NOT_WRITERS) - public)}'
    )


def test_the_gui_makes_no_new_protocol_edit():
    counts = _gui_protocol_edit_counts()
    _ratchets.observe(
        'GUI: protocol edits made outside the API',
        sum(counts.values()),
        sum(_PIN.values()),
        'equal',
    )
    assert counts == _PIN


def test_the_census_sees_each_shape_of_edit():
    source = (
        'def f(self, protocol):\n'
        '    self._protocol.delete_step(step_index=0)\n'
        '    protocol.modify_name(step_index=0, step_name="a")\n'
        '    sequence.modify_autofocus_all_steps(enabled=True)\n'
        "    self._protocol.steps()['Z'] = 1\n"
        "    self._protocol.steps().loc[0, 'Z'] = 1\n"
        '    self.delete_step()\n'
        '    ctx.session.delete_step(protocol, 0)\n'
        '    ctx.scope.protocols.delete_step(protocol, 0)\n'
        '    protocol.steps()\n'
    )
    assert _edits_in(ast.parse(source)) == {
        'delete_step': 1,
        'modify_name': 1,
        'modify_autofocus_all_steps': 1,
        _STEPS_WRITE: 2,
    }
