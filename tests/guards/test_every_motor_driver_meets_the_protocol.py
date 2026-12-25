# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``MotorBoardProtocol`` is the motor drivers' contract, held from both sides.

The protocol was once a type hint nothing checked, and it drifted both
ways: the layers above read thirteen members it did not name
(``detect_present_axes``, ``motorconfig``, ``firmware_version``, ...), and
it named seventeen nothing above the drivers called. A driver written to it
would have come up short at its first use, and nothing would have said so
before a scope did.

So the protocols in ``drivers/protocols.py`` (the motor board's, and the
ones that go with a capability) are held here:

* every motor driver has every member, taking the protocol's parameters;
* a driver with one member of a capability's protocol has them all;
* above the drivers, every member read on a motor driver is a protocol's;
* every member of a protocol is read above the drivers;
* the driver is handed only to a parameter annotated with a protocol, so
  the reads made there are seen too.

And from the drivers' side, for the board drivers this track owns (the
field, null, TMCM-6110 and 5.0 drivers and their bases): every public
member is a protocol's or is called by something outside its class, so a
member nothing calls cannot stand as a second answer; and no attribute is
read through a ``getattr`` or ``hasattr`` default on ``self``.

What counts as a motor driver above the drivers: ``_motion_driver``,
``MotionAPI._driver``, a parameter annotated with one of the protocols, a
name bound from one of those, and a name bound from a function whose return
annotation names one.
"""

import ast
import functools
import importlib
import inspect
import textwrap

from _lumascope.drivers import protocols
from tests.ast_seams import iter_package_modules, module_name, parse_module

_DRIVERS = 'src/_lumascope/drivers'
# The simulation sub-API reaches a board's simulator-only doors after it has
# dispatched on the simulated type; `test_simulator_surface` holds those.
_SIMULATION = 'src/_lumascope/modules/lumascope_api/simulation.py'


def _capability_protocols():
    return (
        protocols.HomesWhole,
        protocols.HomesAxes,
        protocols.StopsForAnInterlock,
        protocols.TakesTextCommands,
        protocols.ReportsDriverStatus,
        protocols.ReadsMotorRegisters,
        protocols.ReportsPositionsNow,
        protocols.ReportsHomeShifts,
        protocols.ChecksItsDrivers,
        protocols.StatesBoardFacts,
        protocols.DrivesFans,
        protocols.ReadsAUnitFile,
        protocols.SetsRunCurrent,
    )


def _all_protocols():
    return (protocols.MotorBoardProtocol, *_capability_protocols())


def _members(protocol) -> set[str]:
    """The names a protocol states: its methods and its annotated attributes."""
    stated = set(vars(protocol)) | set(inspect.get_annotations(protocol))
    return {name for name in stated if not name.startswith('_')}


def _motor_driver_classes():
    """Every class under ``drivers/`` that moves an axis: the motor drivers, found by reading."""
    found = []
    for rel_path, tree in iter_package_modules((_DRIVERS,)):
        for node in tree.body:
            if rel_path.endswith('/protocols.py'):
                continue
            if isinstance(node, ast.ClassDef) and any(
                isinstance(item, ast.FunctionDef) and item.name == 'move_abs_pos'
                for item in node.body
            ):
                found.append(getattr(importlib.import_module(module_name(rel_path)), node.name))
    return found


def _names_a_driver_has(cls) -> set[str]:
    """Its class's names, and the attributes its own code and its bases' assign on ``self``."""
    names = set(dir(cls))
    for base in cls.__mro__[:-1]:
        names |= set(inspect.get_annotations(base))
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(base)))):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
                if isinstance(node, ast.AnnAssign)
                else []
            )
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == 'self'
                ):
                    names.add(target.attr)
    return names


def _shortfalls(cls, protocol) -> list[str]:
    """What ``cls`` lacks of ``protocol``: a member, or a parameter the protocol's caller passes."""
    has = _names_a_driver_has(cls)
    found = []
    for name in sorted(_members(protocol)):
        if name not in has:
            found.append(f'{cls.__name__} has no {name} ({protocol.__name__})')
            continue
        stated = vars(protocol).get(name)
        if not inspect.isfunction(stated):
            continue
        asked = list(inspect.signature(stated).parameters)
        taken = list(inspect.signature(getattr(cls, name)).parameters)
        if taken[: len(asked)] != asked:
            found.append(f'{cls.__name__}.{name} takes {taken}, the protocol {asked}')
    return found


def test_every_motor_driver_has_every_member_of_the_protocol():
    drivers = _motor_driver_classes()
    assert len(drivers) >= 4, f'found only {[cls.__name__ for cls in drivers]}'
    shortfalls = [
        line for cls in drivers for line in _shortfalls(cls, protocols.MotorBoardProtocol)
    ]
    assert not shortfalls, 'not a motor driver by its contract:\n  ' + '\n  '.join(shortfalls)


def test_a_driver_with_part_of_a_capability_has_all_of_it():
    """The API asks for a capability by one member's presence, then uses the others."""
    shortfalls = []
    for cls in _motor_driver_classes():
        has = _names_a_driver_has(cls)
        for protocol in _capability_protocols():
            claims = bool(_members(protocol) & has)
            if protocol is protocols.TakesTextCommands:
                claims = bool(cls.takes_text_commands)
            if claims:
                shortfalls += _shortfalls(cls, protocol)
            elif _members(protocol) & has:
                shortfalls.append(
                    f'{cls.__name__} takes no text commands and has '
                    f'{sorted(_members(protocol) & has)}'
                )
    assert not shortfalls, 'half a capability:\n  ' + '\n  '.join(shortfalls)


def test_every_motor_driver_homes_in_exactly_one_shape():
    """The API builds a full home from whichever of the two a driver has."""
    shapes = {
        cls.__name__: [
            protocol.__name__
            for protocol in (protocols.HomesWhole, protocols.HomesAxes)
            if _members(protocol) <= _names_a_driver_has(cls)
        ]
        for cls in _motor_driver_classes()
    }
    assert not {name: has for name, has in shapes.items() if len(has) != 1}, shapes


# ---------------------------------------------------------------------------
# Above the drivers
# ---------------------------------------------------------------------------


def _names_a_protocol(annotation) -> bool:
    if annotation is None:
        return False
    text = ast.unparse(annotation)
    return any(protocol.__name__ in text for protocol in _all_protocols())


def _terminal_name(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _functions_with_their_class(tree):
    """``(function, enclosing class name or None)`` for every function in the module."""
    stack = [(node, None) for node in tree.body]
    while stack:
        node, cls = stack.pop()
        if isinstance(node, ast.ClassDef):
            stack.extend((child, node.name) for child in node.body)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node, cls
            stack.extend((child, cls) for child in ast.walk(node) if child is not node)


def _returned_positions(tree) -> dict[str, tuple[int, ...] | None]:
    """Per function that returns a driver: None for the driver itself, else its places in the tuple."""
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        returns = node.returns
        if not _names_a_protocol(returns):
            continue
        if isinstance(returns, ast.Subscript) and isinstance(returns.slice, ast.Tuple):
            found[node.name] = tuple(
                index
                for index, element in enumerate(returns.slice.elts)
                if _names_a_protocol(element)
            )
        else:
            found[node.name] = None
    return found


class _Survey:
    """One function's motor drivers: what is read on them and where they are handed on."""

    def __init__(self, function, cls, returned):
        self._cls = cls
        self._names = {
            arg.arg
            for arg in (*function.args.args, *function.args.kwonlyargs)
            if _names_a_protocol(arg.annotation)
        }
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                self._bind(node.targets[0], node.value, returned)
        self.reads = []
        self.handed_on = []
        for node in ast.walk(function):
            self._read(node)

    def _bind(self, target, value, returned):
        if isinstance(target, ast.Name) and self.is_driver(value):
            self._names.add(target.id)
            return
        callee = _terminal_name(value.func) if isinstance(value, ast.Call) else None
        if callee not in returned:
            return
        places = returned[callee]
        if places is None and isinstance(target, ast.Name):
            self._names.add(target.id)
        elif places is not None and isinstance(target, ast.Tuple):
            for place in places:
                if isinstance(target.elts[place], ast.Name):
                    self._names.add(target.elts[place].id)

    def is_driver(self, node) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self._names
        if isinstance(node, ast.Attribute):
            return node.attr == '_motion_driver' or (
                self._cls == 'MotionAPI' and ast.unparse(node) == 'self._driver'
            )
        return (
            isinstance(node, ast.Call)
            and _terminal_name(node.func) == 'getattr'
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == '_motion_driver'
        )

    def _read(self, node):
        if isinstance(node, ast.Attribute) and self.is_driver(node.value):
            if isinstance(node.ctx, ast.Load):
                self.reads.append((node.attr, node.lineno))
            return
        if not isinstance(node, ast.Call):
            return
        asked_by_name = (
            _terminal_name(node.func) in ('getattr', 'hasattr')
            and len(node.args) > 1
            and self.is_driver(node.args[0])
            and isinstance(node.args[1], ast.Constant)
        )
        if asked_by_name:
            self.reads.append((node.args[1].value, node.lineno))
            return
        if _terminal_name(node.func) == 'isinstance':
            return
        given = []
        for arg in (*node.args, *(keyword.value for keyword in node.keywords)):
            given += arg.elts if isinstance(arg, (ast.Tuple, ast.List)) else [arg]
        if any(self.is_driver(arg) for arg in given):
            callables = {_terminal_name(node.func), *(_terminal_name(arg) for arg in given)}
            self.handed_on.append((callables - {None}, node.lineno))


def _above_the_drivers():
    """``(reads, handed_on, takers)`` over everything above the drivers.

    ``reads`` is ``{member: ['file:line', ...]}``; ``handed_on`` is
    ``[('file:line', {callable names at the call})]``; ``takers`` is every
    function, or class by its ``__init__``, with a parameter annotated as a
    protocol.
    """
    reads, handed_on, takers = {}, [], set()
    for rel_path, tree in iter_package_modules(('src/_lumascope', 'ui')):
        if rel_path.startswith(_DRIVERS + '/') or rel_path == _SIMULATION:
            continue
        returned = _returned_positions(tree)
        for function, cls in _functions_with_their_class(tree):
            if any(
                _names_a_protocol(arg.annotation)
                for arg in (*function.args.args, *function.args.kwonlyargs)
            ):
                takers.add(cls if function.name == '__init__' else function.name)
            survey = _Survey(function, cls, returned)
            for member, line in survey.reads:
                reads.setdefault(member, set()).add(f'{rel_path}:{line}')
            handed_on += [(f'{rel_path}:{line}', names) for names, line in survey.handed_on]
    return reads, handed_on, takers


def _every_protocol_member() -> set[str]:
    return set().union(*(_members(protocol) for protocol in _all_protocols()))


def test_nothing_above_the_drivers_reads_a_member_no_protocol_has():
    reads, _, _ = _above_the_drivers()
    assert 'move_abs_pos' in reads, 'the walk found no motor driver above the drivers'
    strays = {
        member: sorted(sites)
        for member, sites in reads.items()
        if member not in _every_protocol_member()
    }
    assert not strays, (
        'read on a motor driver and on no protocol in drivers/protocols.py, so a '
        f'driver may lack it: {strays}'
    )


def test_every_member_of_a_protocol_is_read_above_the_drivers():
    reads, _, _ = _above_the_drivers()
    unread = sorted(_every_protocol_member() - set(reads))
    assert not unread, (
        'on a protocol and read by nothing above the drivers, so every driver '
        f'carries it for no caller: {unread}'
    )


def test_a_motor_driver_is_handed_only_to_a_parameter_that_names_its_protocol():
    """A read made where the driver was handed to is seen only if that parameter says what it is."""
    _, handed_on, takers = _above_the_drivers()
    assert handed_on, 'the walk found the driver handed to nothing'
    unseen = sorted(site for site, names in handed_on if not names & takers)
    assert not unseen, (
        'a motor driver handed to a callable with no parameter annotated as a '
        f'protocol of drivers/protocols.py: {unseen}'
    )


# ---------------------------------------------------------------------------
# What the drivers offer: a public member is a protocol's or something calls it
# ---------------------------------------------------------------------------

# Where a driver's public member may be called from: production code and the
# tools, tests not counting.
_CALLERS = ('src/_lumascope', 'ui', 'qt', 'tools')
_CALLER_SCRIPTS = ('lumaviewpro.py', 'lumaviewpro_qt.py')

# The board drivers this track owns, and the files they and their simulated
# boards live in.
_OWNED_MOTOR_DRIVERS = (
    '_lumascope.drivers.serialboard.SerialBoard',
    '_lumascope.drivers.board_link.LinkedBoard',
    '_lumascope.drivers.motorboard.MotorBoard',
    '_lumascope.drivers.null_motorboard.NullMotionBoard',
    '_lumascope.drivers.tmcm6110.Tmcm6110Board',
    '_lumascope.drivers.el0940_motorboard.El0940MotorBoard',
)
_OWNED_DRIVER_FILES = tuple(
    f'{_DRIVERS}/{name}.py'
    for name in (
        'serialboard',
        'board_link',
        'motorboard',
        'motorconfig',
        'null_motorboard',
        'tmcm6110',
        'el0940_motorboard',
        'simulated_motorboard',
        'ledboard',
        'null_ledboard',
        'el0940_ledboard',
        'simulated_ledboard',
    )
)

# A public member nothing outside its class calls and no protocol names, each
# with why it is public. Only shrinks: an entry that is called, renamed private
# or deleted goes from here in the same commit.
_PUBLIC_FOR_THEIR_OWN = {
    'SerialBoard.baudrate': "the port's setting, read by the open; a subclass sets it first",
    'SerialBoard.bytesize': "the port's setting, read by the open",
    'SerialBoard.parity': "the port's setting, read by the open",
    'SerialBoard.stopbits': "the port's setting, read by the open",
    'SerialBoard.speaks_5_0': "the detect's verdict, read by another_drivers_board",
    'LinkedBoard.verbs': "the verbs INFO listed, read by a 5.0 driver's own capability checks",
    'MotorBoard.axes_config': "the axes and limits each axis's command is checked against",
    'NullMotionBoard.axes_config': "the axes and limits each axis's command is checked against",
    'Tmcm6110Board.axes_config': "the axes and limits each axis's command is checked against",
    'El0940MotorBoard.axes_config': "the axes and limits each axis's command is checked against",
    'El0940MotorBoard.BOARD_WORD': "the board= the 5.0 base matches the board's INFO against",
    'El0940MotorBoard.LABEL': 'the name the 5.0 base logs and raises under',
    'El0940MotorBoard.USB_ID': 'the USB ids the 5.0 base discovers the board by',
    'El0940LedBoard.BOARD_WORD': "the board= the 5.0 base matches the board's INFO against",
    'El0940LedBoard.LABEL': 'the name the 5.0 base logs and raises under',
    'El0940LedBoard.USB_ID': 'the USB ids the 5.0 base discovers the board by',
}


def _owned_classes(paths):
    found = []
    for path in paths:
        module, _, name = path.rpartition('.')
        found.append(getattr(importlib.import_module(module), name))
    return found


def _every_protocol_member_of_the_drivers() -> set[str]:
    return set().union(
        *(
            _members(protocol)
            for protocol in vars(protocols).values()
            if inspect.isclass(protocol)
            and protocol.__module__ == protocols.__name__
            and getattr(protocol, '_is_protocol', False)
        )
    )


def _public_members_of_its_own(cls) -> set[str]:
    """The public names ``cls`` itself defines or assigns on ``self``, not its bases'."""
    names = {name for name in vars(cls) if not name.startswith('_')}
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(cls)))):
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == 'self'
                and not target.attr.startswith('_')
            ):
                names.add(target.attr)
    return names


def _is_self(node) -> bool:
    return isinstance(node, ast.Name) and node.id == 'self'


@functools.cache
def _names_called_on_another() -> frozenset[str]:
    """Every member name production code reads on a receiver that is not ``self``,
    by attribute or by ``getattr``, ``hasattr`` or ``setattr`` with a literal."""
    modules = [*iter_package_modules(_CALLERS), *((p, parse_module(p)) for p in _CALLER_SCRIPTS)]
    names = set()
    for rel_path, tree in modules:
        if '/tests/' in rel_path:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and not _is_self(node.value):
                names.add(node.attr)
            elif (
                isinstance(node, ast.Call)
                and _terminal_name(node.func) in ('getattr', 'hasattr', 'setattr')
                and len(node.args) > 1
                and not _is_self(node.args[0])
                and isinstance(node.args[1], ast.Constant)
            ):
                names.add(node.args[1].value)
    return frozenset(names)


def members_nothing_calls(classes) -> set[str]:
    """``Class.member`` for each public member of ``classes`` that no protocol
    names and nothing outside its class calls, the named ones aside."""
    protocol_members = _every_protocol_member_of_the_drivers()
    called = _names_called_on_another()
    return {
        f'{cls.__name__}.{name}'
        for cls in classes
        for name in _public_members_of_its_own(cls)
        if name not in protocol_members and name not in called
    }


def named_but_called(classes) -> set[str]:
    """Entries of ``_PUBLIC_FOR_THEIR_OWN`` for ``classes`` that are no longer
    public members nothing calls."""
    names = {cls.__name__ for cls in classes}
    stands = members_nothing_calls(classes)
    return {
        entry
        for entry in _PUBLIC_FOR_THEIR_OWN
        if entry.partition('.')[0] in names and entry not in stands
    }


def test_every_public_member_of_a_motor_driver_is_a_protocols_or_called():
    """A member nothing calls is a second store or a dead door waiting to be
    trusted; the drivers once carried dozens, each copied into the next."""
    classes = _owned_classes(_OWNED_MOTOR_DRIVERS)
    unexplained = sorted(members_nothing_calls(classes) - set(_PUBLIC_FOR_THEIR_OWN))
    assert not unexplained, (
        'public on a driver, named by no protocol and called by nothing outside its '
        f'class: delete it or make it private: {unexplained}'
    )
    stale = sorted(named_but_called(classes))
    assert not stale, f'named in _PUBLIC_FOR_THEIR_OWN and no longer uncalled: {stale}'


def test_no_owned_driver_reads_its_own_attribute_through_a_default():
    """An attribute is set by its constructor; a ``getattr(self, 'x', default)``
    or ``hasattr(self, 'x')`` stands a default in for one a board built some
    other way might lack."""
    found = []
    for rel_path in _OWNED_DRIVER_FILES:
        for node in ast.walk(parse_module(rel_path)):
            if (
                isinstance(node, ast.Call)
                and _terminal_name(node.func) in ('getattr', 'hasattr')
                and node.args
                and _is_self(node.args[0])
                and len(node.args) > 1
                and isinstance(node.args[1], ast.Constant)
            ):
                found.append(f'{rel_path}:{node.lineno} {ast.unparse(node)}')
    assert not found, f'an attribute read through a default: {found}'
