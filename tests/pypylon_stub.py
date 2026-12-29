# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Typed stand-in for the pypylon SDK in unit tests.

The previous blanket ``sys.modules`` MagicMock made every ``pylon.*``
symbol a MagicMock, so ``ImageHandler`` (which subclasses
``pylon.ImageEventHandler``) could not be instantiated -- a metaclass
conflict at class construction -- and the whole Pylon callback layer
was only testable by reading source text. This stub provides real
classes for the seams that need them (event-handler bases to subclass
and instantiate; exception types usable in ``except`` clauses; int
enum constants) while module-level ``__getattr__`` falls back to
MagicMock for everything else, so untouched call sites behave exactly
as they did under the blanket mock.

Install via tests/conftest.py install_mock_deps; never import the real
pypylon here -- the stub must work on machines without the SDK.
"""

from __future__ import annotations

import types
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Exceptions -- real BaseException subclasses so production `except`
# clauses work when tests raise them through driver code.
# ---------------------------------------------------------------------------


class GenericException(Exception):  # noqa: N818 -- mirrors the pypylon SDK class name exactly
    pass


class RuntimeException(GenericException):
    pass


class TimeoutException(GenericException):
    pass


class AccessException(GenericException):
    pass


class OutOfRangeException(GenericException):
    """A value outside a node's min/max. Named to mirror the SDK class exactly. Modelled because it is the class a
    refused gain actually arrives as, and because it is NOT a RuntimeException
    subclass in the real SDK (MRO checked against the installed pypylon:
    OutOfRangeException -> GenericException -> Exception). A driver that catches
    only RuntimeException therefore does not see it."""


class LogicalErrorException(GenericException):
    pass


# ---------------------------------------------------------------------------
# Subclassable handler bases -- mirror the pypylon virtual-method
# surface the drivers override. No-op bodies: the SDK base does nothing
# until the subclass overrides.
# ---------------------------------------------------------------------------


class ImageEventHandler:
    """Stand-in for pylon.ImageEventHandler (C++ CImageEventHandler)."""

    def OnImageGrabbed(self, camera, grab_result) -> None:
        pass

    def OnImagesSkipped(self, camera, count_of_skipped_images) -> None:
        pass


class ConfigurationEventHandler:
    """Stand-in for pylon.ConfigurationEventHandler."""

    def OnCameraDeviceRemoved(self, camera) -> None:
        pass

    def OnAttach(self, camera) -> None:
        pass

    def OnOpened(self, camera) -> None:
        pass

    def OnClosed(self, camera) -> None:
        pass


class AcquireContinuousConfiguration:
    """Stand-in for the SDK's default continuous-grab configuration."""


# ---------------------------------------------------------------------------
# Node types -- real classes, because a driver tells what a node is by its
# type (isinstance), as pypylon hands back each node as its most derived
# interface. Checked against pypylon 26.04.1's emulator: the value types
# answer GetValue (an enumeration its symbolic name), IFloat and IInteger
# GetUnit as well; a command, category, register, port or enum entry
# has no GetValue at all. A test builds a node with its value, unit and
# readability; a value that is an exception is raised by GetValue.
# ---------------------------------------------------------------------------


class _Node:
    def __init__(
        self, value=None, *, unit: str = '', readable: bool = True, writable: bool = False
    ):
        self._value = value
        self._unit = unit
        self.readable = readable
        self.writable = writable


class _ValueNode(_Node):
    def GetValue(self):
        if isinstance(self._value, BaseException):
            raise self._value
        return self._value

    def SetValue(self, value):
        """Takes the value; a node built with an exception as its value raises it."""
        if isinstance(self._value, BaseException):
            raise self._value
        self._value = value


class _UnitNode(_ValueNode):
    def GetUnit(self) -> str:
        return self._unit


class IInteger(_UnitNode):
    pass


class IFloat(_UnitNode):
    pass


class IBoolean(_ValueNode):
    pass


class IString(_ValueNode):
    pass


class IEnumeration(_ValueNode):
    pass


class ICommand(_Node):
    pass


class ICategory(_Node):
    pass


class IRegister(_Node):
    pass


class IPort(_Node):
    pass


class IEnumEntry(_Node):
    pass


class PlaceholderParameter:
    """pypylon 26.10's answer for a name a node map lacks.

    From 26.6 ``GetNode`` and the instant camera's attribute answer this for
    an absent name instead of raising. Every member LVP reaches raises
    ``LogicalErrorException`` -- the bounds and ``Value`` at access, the
    methods at their call, an assignment to ``Value`` -- except
    ``GetCurrentEntry``, which it does not have (``AttributeError``); it is
    neither readable nor writable. Measured on Basler's emulator and a
    daA3840 body on 26.10 (Firmware
    ``reference/bench/camera/2026-11-15_pypylon_26_10_daa3840_body.md``).
    """

    readable = False
    writable = False
    _PROPERTIES = frozenset({'Value', 'Min', 'Max', 'Inc'})

    def __init__(self, name: str):
        object.__setattr__(self, '_name', name)

    def _absent(self) -> LogicalErrorException:
        return LogicalErrorException(
            f"Cannot get value of 'Camera/{self._name}': node not existing"
        )

    def __getattr__(self, attr):
        if attr.startswith('__') or attr == 'GetCurrentEntry':
            raise AttributeError(attr)
        if attr in self._PROPERTIES:
            raise self._absent()

        def _member(*_args, **_kwargs):
            raise self._absent()

        return _member

    def __setattr__(self, attr, value):
        raise self._absent()


class NodeMap:
    """A node map holding ``nodes``, as pypylon 26.10's answers it: ``Contains``
    is whether it holds the name, and ``GetNode`` of a name it lacks answers a
    ``PlaceholderParameter``."""

    def __init__(self, nodes=None):
        self.nodes = dict(nodes or {})

    def Contains(self, name: str) -> bool:
        return name in self.nodes

    def GetNode(self, name: str):
        if name in self.nodes:
            return self.nodes[name]
        return PlaceholderParameter(name)


def IsReadable(node) -> bool:
    """genicam.IsReadable stand-in: a None node is unreadable, as is one a
    test built unreadable; anything else a test supplies (MagicMock or fake
    node) counts as readable."""
    return node is not None and getattr(node, 'readable', True) is not False


def IsImplemented(node) -> bool:
    """genicam.IsImplemented stand-in: every node a test supplies is, unless it
    is built with ``implemented`` False."""
    return node is not None and getattr(node, 'implemented', True) is not False


def IsWritable(node) -> bool:
    """genicam.IsWritable stand-in: a None node is not writable, nor is a stub
    node built without ``writable=True``; a MagicMock a test supplies counts as
    writable. A writability that is an exception is raised, as an access the
    camera did not answer."""
    writable = getattr(node, 'writable', True)
    if isinstance(writable, BaseException):
        raise writable
    return node is not None and writable is not False


# Real pypylon PixelType enum values, so a grab result's pixel type maps to
# the same significant-bit depth the SDK reports.
_PIXEL_TYPE_BITS = {0x01080001: 8, 0x01100003: 10, 0x01100005: 12}


def BitDepth(pixel_type) -> int:
    """pylon.BitDepth stand-in: significant bits for a PixelType (Mono8 -> 8,
    Mono12 -> 12). An unmodeled type raises (KeyError) rather than guessing, so
    a test that supplies an unknown pixel type fails loudly and the type gets
    added here -- never silently scaled at a wrong depth."""
    return _PIXEL_TYPE_BITS[pixel_type]


def _stub_module(name: str, members: dict) -> types.ModuleType:
    """Build a module whose unknown attributes fall back to MagicMock,
    mirroring the blanket-mock behavior for symbols the stub does not
    model explicitly."""
    mod = types.ModuleType(name)
    for key, value in members.items():
        setattr(mod, key, value)

    def _fallback(attr, _name=name):
        if attr.startswith('__'):
            raise AttributeError(attr)
        return MagicMock(name=f'{_name}.{attr}')

    mod.__getattr__ = _fallback
    return mod


_PYLON_MEMBERS = {
    'ImageEventHandler': ImageEventHandler,
    'ConfigurationEventHandler': ConfigurationEventHandler,
    'AcquireContinuousConfiguration': AcquireContinuousConfiguration,
    'GenericException': GenericException,
    'RuntimeException': RuntimeException,
    'TimeoutException': TimeoutException,
    'AccessException': AccessException,
    'LogicalErrorException': LogicalErrorException,
    'OutOfRangeException': OutOfRangeException,
    # Enum stand-ins: distinct ints so identity/equality checks behave.
    'GrabStrategy_LatestImageOnly': 1,
    'GrabLoop_ProvidedByInstantCamera': 2,
    'RegistrationMode_Append': 3,
    'RegistrationMode_ReplaceAll': 4,
    'Cleanup_Delete': 5,
    # The version accessors, answering as pypylon 26.10 does (checked
    # in-process): the session's environment probe reads them at every
    # bring-up, and the fallback's MagicMock has no dunder.
    'GetPylonVersion': lambda: [12, 5, 2, 1565],
    'GetPylonVersionString': lambda: '12.5.2.1565',
    '__version__': '26.10',
}

_GENICAM_MEMBERS = {
    'GenericException': GenericException,
    'RuntimeException': RuntimeException,
    'TimeoutException': TimeoutException,
    'AccessException': AccessException,
    'LogicalErrorException': LogicalErrorException,
    'OutOfRangeException': OutOfRangeException,
    'IsReadable': IsReadable,
    'IsImplemented': IsImplemented,
    'IsWritable': IsWritable,
    'IInteger': IInteger,
    'IFloat': IFloat,
    'IBoolean': IBoolean,
    'IString': IString,
    'IEnumeration': IEnumeration,
    'ICommand': ICommand,
    'ICategory': ICategory,
    'IRegister': IRegister,
    'IPort': IPort,
    'IEnumEntry': IEnumEntry,
    # Increment modes, with the values the real SDK reports (checked
    # against pypylon 26.04.1). These MUST be modelled rather than left
    # to the MagicMock fallback: the fallback hands out a NEW mock per
    # attribute access, so production code comparing a node's reported
    # mode against genicam.fixedIncrement compares two different mocks,
    # never matches, and silently takes its "no usable increment" path
    # under test while behaving correctly against real hardware.
    'fixedIncrement': 1,
    'listIncrement': 2,
    'noIncrement': 0,
}

pylon = _stub_module('pypylon.pylon', _PYLON_MEMBERS)
genicam = _stub_module('pypylon.genicam', _GENICAM_MEMBERS)
pypylon = _stub_module('pypylon', {'pylon': pylon, 'genicam': genicam})
