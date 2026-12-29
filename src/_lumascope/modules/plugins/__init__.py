# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Plugin platform for LumaViewPro.

Single platform, namespace-scoped registries, lifecycle-aware.
For plugin authors: docs/plugin-tutorial.md

Five namespaces hardcoded for 4.x: panels, ui, post_processing,
live_processing, rest. Adding another is a deliberate platform-spec
change, not a runtime extension. The surfaces map to where LumaViewPro
can be extended: a panel in the window, described as data, the Kivy
window's widget tree, batch processing of saved captures, per-frame
processing during capture, and external HTTP clients. New extension
surfaces should be considered against those axes before a new namespace
is added.

Plugin authors implement:
    __version__ = "X.Y.Z"
    spec = PluginSpec(...)
    PLUGIN_API_LEVEL_NEEDED = N                 # optional
    def register(ctx): ...
    def unregister(ctx): ...                    # optional

``ctx`` is the ScopeSession hosting the plugin. A host asks for plugins
where it brings its session up (``ScopeSession.create``'s ``plugins``); the
session discovers them via entry_points group 'lvp.plugins'.
"""

from __future__ import annotations

import enum
import importlib.metadata
import logging
import math
import os
import pathlib
import re
import threading
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable, Mapping

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from _lumascope.modules.closed_sets import refuse_unless_offered
from _lumascope.lib.lumascope_error import LumascopeError
from _lumascope.lib.real_numbers import is_integer_number
from _lumascope.modules.exceptions import (
    AlreadyStartedError,
    ArgumentRefusedError,
    PanelRunStoppedError,
    PluginError,
    PluginFailedError,
    PluginNotLoadedError,
    PluginProcessorSkippedError,
    PluginRunRefusedError,
    PostProcessingOperation,
    PostProcessingStoppedError,
    Quiet,
    Refusal,
    RefusalCause,
)
from _lumascope.drivers.camera import Frame
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.api_surface import FilePath, api, api_fields, host_wiring
from _lumascope.modules.operation import Operation
from _lumascope.modules.plugins.panel import (
    LiveRun,
    Panel,
    PanelRunEnd,
    PanelRunInputs,
    PanelRunResult,
    PanelRunState,
    PanelValue,
    ProgressFigures,
    checked_values,
    description_refused,
    run_button_in,
)
from _lumascope.modules.plugins.processor import (
    PostProcessor,
    ProcessorInputs,
    processor_refused,
)
from _lumascope.modules.run_outcome import FilesOutcome
from _lumascope.modules.sequential_io_executor import slow_task_budget

logger = logging.getLogger('LVP')


ENTRY_POINT_GROUP = 'lvp.plugins'

# The oldest version of each known plugin this LumaViewPro works with.
# A plugin's requires_lvp_version only guards the other direction, so a
# plugin older than a host change it reaches would otherwise load and
# fail mid-use. A host change the plugin must follow raises the value
# here, in the same commit, to the plugin version that follows it.
MINIMUM_PLUGIN_VERSIONS = {
    'etaluma_engineering': '1.0.276',
}

# Etaluma's bench tool. Once installed it cannot be disabled any other way,
# so a host started with no_engineering leaves it out before it is imported:
# the machine behaves as if it were not installed.
ENGINEERING_PLUGIN = 'etaluma_engineering'

# What this LumaViewPro does that a plugin may rely on, within its major
# version: no version can say it, since version.txt names the promoted
# release and many trunk commits share one beta number. A commit that
# changes behaviour a plugin relies on raises it by one, in that commit,
# with its row in docs/api-changelog.md. A plugin states the lowest level
# it runs on as its module's PLUGIN_API_LEVEL_NEEDED, a constant and not a
# PluginSpec field: a host that does not know a field fails the plugin's
# import with a TypeError, before it can say which LumaViewPro it needs.
PLUGIN_API_LEVEL = 418


class PluginsToLoad(enum.StrEnum):
    """Which plugins a host asks its session to load as it brings it up (``ScopeSession.create``'s ``plugins``).

    Attributes:
        ALL: Every installed plugin, then the built-ins.
        ALL_BUT_ENGINEERING: For Etaluma's own builds; a caller asks for
            ``ALL``. Leaves out the installed plugin named
            ``etaluma_engineering``, unreported, as if it were not
            installed.
    """

    ALL = 'all'
    ALL_BUT_ENGINEERING = 'all_but_engineering'


class UIMountPoint(enum.StrEnum):
    """Where the host attaches a plugin's widget: the mounts it knows how to attach.

    Not published: the one mount is the Kivy window's, which the Qt window
    replaces, so no plugin outside Etaluma is promised it; a mount a plugin
    may rely on comes with members of its own. A mount is added when a real
    consumer needs one, with a widget-shape contract for that mount.

    Attributes:
        LEFT_SIDEBAR_ACCORDION: An item of the left sidebar's accordion; the
            builder answers a ``kivy.uix.accordion.AccordionItem``.
    """

    LEFT_SIDEBAR_ACCORDION = 'left_sidebar.accordion'


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PluginRegistrationError(Refusal, PluginError):
    """A plugin asked a namespace for something this LumaViewPro does not give.

    The plugin is NOT loaded and the app continues. The loader catches the
    raise from the plugin's register(ctx) and reports it as that plugin's
    load failure. The same registration fails again unchanged, so its cause
    is the request.

    Attributes:
        reason: ``'name_taken'`` -- the namespace already holds a plugin of
            that name; ``'rest_namespace_reserved'`` -- a plugin cannot add
            REST routes in this release. A panel's description refused
            (``PanelRegistry.register``): ``'panel_empty'`` -- it holds no
            tab; ``'not_a_tab'`` -- one of its tabs is not a ``Tab``;
            ``'tab_empty'`` -- a tab holds no control; ``'folded_empty'`` --
            a ``Folded`` holds no control; ``'folded_in_folded'``
            -- a ``Folded`` holds a ``Folded``; ``'not_a_control'`` -- a tab
            holds something that is not one of the control kinds;
            ``'key_empty'`` -- a control's key or a run's name is empty;
            ``'key_taken'`` -- a key or run name names two of its controls,
            so a run's values would collide; ``'option_repeated'`` -- a
            choice lists an option twice; ``'default_not_offered'`` -- a
            choice's default is not among its options; ``'default_not_a_number'``
            -- a number box's default is not a number of its kind. A
            post-processor's description refused
            (``PostProcessingRegistry.register``): the reasons of its
            controls, as a panel's, and ``'name_not_a_folder'`` -- the
            plugin's name cannot name the folder its files go into.
    """

    title = 'Plugin Not Registered'
    causes = dict.fromkeys(
        (
            'name_taken',
            'rest_namespace_reserved',
            'panel_empty',
            'not_a_tab',
            'tab_empty',
            'folded_empty',
            'folded_in_folded',
            'not_a_control',
            'key_empty',
            'key_taken',
            'option_repeated',
            'default_not_offered',
            'default_not_a_number',
            'name_not_a_folder',
        ),
        RefusalCause.REQUEST,
    )

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@api_fields(
    'name',
    'version',
    'requires_lvp_version',
    'description',
    'capabilities',
    'author',
    'url',
    'auto_run_on_protocol_complete',
)
@dataclass(frozen=True)
class PluginSpec:
    """What a plugin says about itself when it registers.

    Attributes:
        name: The plugin's name, unique within a namespace.
        version: The plugin's version.
        requires_lvp_version: The LumaViewPro versions it runs on, as a
            PEP 440 version specifier: ``'>=4.0.0'``, ``'~=4.0.0'`` (4.0.x),
            ``'>=4.0,<5'``. The host is compared by its leading release,
            ``X.Y.Z``, whatever follows it (``4.0.0-beta48`` is 4.0.0). A
            value that is not a specifier, or is empty, is not met.
        description: One sentence saying what the plugin does.
        capabilities: The API surfaces it uses, as dotted paths
            (``'scope.imaging'``). A declaration only: nothing in the host
            reads it, and nothing enforces it.
        author: Its author.
        url: Its web address.
        auto_run_on_protocol_complete: For a post-processing plugin, True
            hands its processor the folder of every run ``start_protocol``
            starts, whoever started it, once its files are on disk and its
            hyperstack build has ended; no other run is handed on.
    """

    name: str
    version: str
    requires_lvp_version: str
    description: str
    capabilities: tuple[str, ...] = ()
    author: str = ''
    url: str = ''
    auto_run_on_protocol_complete: bool = False


@api_fields('name', 'version', 'namespace')
@dataclass(frozen=True)
class PluginStatus:
    """A loaded plugin, for health reports.

    Attributes:
        name: The plugin's name, from its spec.
        version: The plugin's version, from its spec.
        namespace: The namespace it registered in: ``panels``, ``'ui'``
            (the Kivy window's widget mounts, not published),
            ``post_processing``, ``live_processing`` or ``rest``.
    """

    name: str
    version: str
    namespace: str


@api_fields('name', 'version', 'message')
@dataclass(frozen=True)
class PluginNotLoaded:
    """A plugin that did not load, and why.

    It has no namespace: a plugin is filed under one only by registering,
    which a plugin that never loaded did not do.

    Attributes:
        name: The plugin's name, or its entry point's when it has no spec.
        version: The plugin's version, or '' when it is not known.
        message: Why it did not load, in words a person can act on.
    """

    name: str
    version: str
    message: str


@api_fields('plugin_name', 'namespace', 'hook', 'exc_type', 'message')
@dataclass(frozen=True)
class PluginRuntimeFailure:
    """The record of a plugin handler's failure, raised or returned; a record, never raised.

    Not a load failure: the plugin loaded, then failed in a call the host
    made to it, such as its auto-run processor. Reported once and kept in
    ``NamespaceHealth.runtime_failures``, naming the plugin.

    Attributes:
        plugin_name: The plugin that failed.
        namespace: The namespace the plugin is registered in.
        hook: What the host was calling the plugin for, such as
            ``auto_run_on_protocol_complete``, ``processor``, ``panel_run``,
            ``mount`` or ``ui_event``.
        exc_type: The name of the exception's class, or '' when the plugin
            failed by what it returned rather than by raising.
        message: The account of the failure given with it (a failed
            ProcessorResult's message, or what the host found wrong with
            what the plugin returned), else the exception's text.
    """

    plugin_name: str
    namespace: str
    hook: str
    exc_type: str
    message: str


@api_fields('namespace', 'loaded', 'runtime_failures')
@dataclass(frozen=True)
class NamespaceHealth:
    """One namespace's registered plugins and their failures, read once.

    Attributes:
        namespace: The namespace this snapshot is of: ``panels``, ``'ui'``
            (the Kivy window's widget mounts, not published),
            ``post_processing``, ``live_processing`` or ``rest``.
        loaded: The plugins registered in this namespace when the
            snapshot was taken.
        runtime_failures: Every failure of a plugin handler in this
            namespace since it was created, raised or returned, oldest
            first; never trimmed.
    """

    namespace: str
    loaded: tuple[PluginStatus, ...]
    runtime_failures: tuple[PluginRuntimeFailure, ...]


@api_fields('namespaces', 'not_loaded')
@dataclass(frozen=True)
class PluginHealth:
    """Every namespace's health and the plugins that did not load.

    Attributes:
        namespaces: One snapshot per namespace, in the order ``panels``,
            ``'ui'`` (the Kivy window's widget mounts, not published),
            ``post_processing``, ``live_processing``, ``rest``.
        not_loaded: Every plugin that did not load, in the order discovery
            met them.
    """

    namespaces: tuple[NamespaceHealth, ...]
    not_loaded: tuple[PluginNotLoaded, ...]


@api_fields('success', 'outputs', 'message')
@dataclass(frozen=True)
class ProcessorResult:
    """What a post-processing processor answers to the host that called it.

    The host logs a success with its message and what it made, and reports
    a failure to the person with its message.

    Attributes:
        success: Whether the processor did what it was asked. One cut short
            by its stop (``ProcessorInputs.is_stopping``) answers True with
            what it made: False is a failure, told as one even after a stop.
        outputs: The absolute paths of the files it wrote.
        message: A one-line summary for the person using the microscope.
    """

    success: bool
    outputs: tuple[FilePath, ...] = ()
    message: str = ''


# ---------------------------------------------------------------------------
# Per-namespace registries
# ---------------------------------------------------------------------------


class _BaseNamespace:
    """Common state for the five namespace registries."""

    NAMESPACE: str = ''

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # The one record of who is registered here: plugin name -> (its spec,
        # what it registered). health() and the namespace's reads all come
        # from it, so a plugin is listed as loaded exactly while its
        # registration is held.
        self._entries: dict[str, tuple[PluginSpec, Any]] = {}
        self._runtime_failures: list[PluginRuntimeFailure] = []

    def _record_runtime_error(
        self, plugin_name: str, hook: str, exc_type: str, message: str
    ) -> None:
        self._runtime_failures.append(
            PluginRuntimeFailure(
                plugin_name=plugin_name,
                namespace=self.NAMESPACE,
                hook=hook,
                exc_type=exc_type,
                message=message,
            )
        )

    def health(self) -> NamespaceHealth:
        with self._lock:
            return NamespaceHealth(
                namespace=self.NAMESPACE,
                loaded=tuple(
                    PluginStatus(name=spec.name, version=spec.version, namespace=self.NAMESPACE)
                    for spec, _registered in self._entries.values()
                ),
                runtime_failures=tuple(self._runtime_failures),
            )

    def _assert_unique(self, spec: PluginSpec) -> None:
        if spec.name in self._entries:
            raise PluginRegistrationError(
                'name_taken', f"Plugin '{spec.name}' already registered in '{self.NAMESPACE}'"
            )

    def _discard(self, plugin_name: str) -> None:
        """Remove *plugin_name*'s registration, if it has one here.

        The host's, for a plugin that did not load: what its register()
        registered before it raised goes with it.
        """
        with self._lock:
            self._entries.pop(plugin_name, None)


@host_wiring('mounts')
class UIRegistry(_BaseNamespace):
    """Plugins that add widgets at the window's mount points; not published, as its mounts are not."""

    NAMESPACE = 'ui'

    def register(
        self, spec: PluginSpec, mount_point: UIMountPoint, builder: Callable[[], object]
    ) -> None:
        """Add a widget at a mount point.

        The builder and the widget's handlers run on the UI thread, where a
        member that waits is refused. A builder that raises is reported as
        the plugin's failure and the rest of the window comes up. The host
        does not lock a mounted widget while a run holds the scope: the
        plugin grays its own controls from the session's run-state
        listeners, so a control that must stay live, such as its own Stop,
        does.

        Args:
            spec: The plugin.
            mount_point: Where the widget is attached, a ``UIMountPoint`` or
                its plain string.
            builder: Takes no arguments and answers the widget, for
                ``LEFT_SIDEBAR_ACCORDION`` a Kivy ``AccordionItem``. The host
                calls it at attach time, once the window's widget tree
                exists, not at registration.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, a mount the host does
                not attach.
            PluginRegistrationError: ``'name_taken'``, the namespace already
                holds a plugin of that name.
        """
        mount = refuse_unless_offered(UIMountPoint, mount_point, 'mount_point')
        with self._lock:
            self._assert_unique(spec)
            self._entries[spec.name] = (spec, (mount, builder))

    def mounts(self) -> tuple[tuple[str, UIMountPoint, Callable[[], object]], ...]:
        """Return (plugin_name, mount_point, builder) tuples for the host
        to attach during widget-tree construction. Returned list is a
        snapshot; subsequent registrations don't appear here."""
        with self._lock:
            return tuple(
                (name, mp, builder) for name, (_spec, (mp, builder)) in self._entries.items()
            )


class PostProcessingRegistry(_BaseNamespace):
    """Plugins that process saved files.

    Each registers a processor, which the host hands every folder
    ``start_protocol`` makes when the plugin's spec asks
    (``PluginSpec.auto_run_on_protocol_complete``), and which any caller
    can fetch with ``get`` and call itself. One registered as a
    ``PostProcessor`` also says its title and controls, so a person or a
    client runs it on a folder they choose
    (``PostProcessingAPI.start_processor``).
    """

    NAMESPACE = 'post_processing'

    def __init__(self, *, failed: Callable[..., None]) -> None:
        super().__init__()
        self._failed = failed

    @api(in_process=True)
    def register(
        self,
        spec: PluginSpec,
        processor: Callable[[str, dict, str], ProcessorResult] | PostProcessor,
    ) -> None:
        """Register a processor of saved files.

        A ``PostProcessor``'s description is checked here, never when it is
        drawn.

        Args:
            spec: The plugin.
            processor: A ``PostProcessor``, which a person can run, or a
                callable, which only a protocol's end and ``get``'s caller
                run. After a run a ``PostProcessor`` is run with its
                controls' defaults. The callable is called
                ``processor(input_dir, manifest, output_dir)``
                with the folder to read, the run's manifest and the folder to
                write into; answers a ``ProcessorResult``. After a run
                ``start_protocol`` started, ``input_dir`` is the run's
                folder, ``manifest`` is ``{'protocol_name', 'run_dir',
                'trigger_source'}`` and ``output_dir`` is
                ``<run folder>/<spec.name>``, made before the call, so a
                plugin's files are never mixed with the run's or another
                plugin's.

        Raises:
            PluginRegistrationError: ``'name_taken'``, the namespace already
                holds a plugin of that name; ``'not_a_control'``,
                ``'key_empty'``, ``'key_taken'``, ``'option_repeated'``,
                ``'default_not_offered'``, ``'default_not_a_number'`` or
                ``'name_not_a_folder'``, a ``PostProcessor``'s description
                is refused, saying where.
        """
        if isinstance(processor, PostProcessor):
            refused = processor_refused(spec.name, processor)
            if refused is not None:
                raise PluginRegistrationError(*refused)
        with self._lock:
            self._assert_unique(spec)
            # Store (spec, processor) so .handlers() can hand the spec
            # back to consumers that need its flags (e.g. auto-run gate).
            self._entries[spec.name] = (spec, processor)

    @api(in_process=True)
    def get(self, name: str) -> Callable[[str, dict, str], ProcessorResult] | None:
        """The processor a plugin registered, to call it directly.

        Args:
            name: The plugin's name.

        Returns:
            Callable | None: The processor, called
                ``processor(input_dir, manifest, output_dir)``, or None when
                no plugin of that name is registered here. A
                ``PostProcessor`` is answered as such a callable, which runs
                it with its controls' defaults.

        Raises:
            Nothing.
        """
        with self._lock:
            entry = self._entries.get(name)
        return self._called_with_a_manifest(*entry) if entry is not None else None

    def _called_with_a_manifest(
        self, spec: PluginSpec, processor: Callable | PostProcessor
    ) -> Callable[[str, dict, str], ProcessorResult]:
        """What was registered as ``processor(input_dir, manifest, output_dir)``: a callable as it is, a ``PostProcessor`` run with its defaults."""
        if not isinstance(processor, PostProcessor):
            return processor

        def with_its_defaults(input_dir: str, manifest: dict, output_dir: str) -> ProcessorResult:
            return processor.process(
                self.inputs_of(
                    spec.name,
                    input_folder=input_dir,
                    output_folder=output_dir,
                    manifest=manifest,
                    values=checked_values(processor.controls, {}),
                )
            )

        return with_its_defaults

    def inputs_of(
        self,
        plugin_name: str,
        *,
        input_folder: FilePath,
        output_folder: FilePath,
        manifest: dict,
        values: dict[str, PanelValue],
        on_progress: Callable[[float, str | None], None] | None = None,
        stop_requested: Callable[[], bool] = lambda: False,
    ) -> ProcessorInputs:
        """What one run of the plugin's ``PostProcessor`` is handed; one nobody follows has no progress and no stop."""
        return ProcessorInputs(
            input_folder=pathlib.Path(input_folder),
            output_folder=pathlib.Path(output_folder),
            manifest=manifest,
            values=values,
            on_progress=on_progress,
            stop_requested=stop_requested,
            figures=ProgressFigures(plugin_name, 'processor_progress', self._failed),
        )

    def described(self) -> dict[str, PostProcessor]:
        """Each ``PostProcessor`` registered here, by its plugin's name, in the order they registered."""
        with self._lock:
            return {
                name: processor
                for name, (_spec, processor) in self._entries.items()
                if isinstance(processor, PostProcessor)
            }

    @api(in_process=True)
    def names(self) -> tuple[str, ...]:
        """The names of the plugins registered here.

        Raises:
            Nothing.
        """
        with self._lock:
            return tuple(self._entries.keys())

    def handlers(self) -> tuple[tuple[PluginSpec, Callable], ...]:
        """Return (spec, processor) tuples for every registered plugin.

        Snapshot semantics: subsequent registrations won't appear in
        the returned tuple. Consumers iterate and apply per-plugin
        gates (e.g. spec.auto_run_on_protocol_complete). Each processor is
        answered as ``get`` answers it.
        """
        with self._lock:
            entries = tuple(self._entries.values())
        return tuple((spec, self._called_with_a_manifest(spec, it)) for spec, it in entries)


class LiveProcessingRegistry(_BaseNamespace):
    """Plugins that listen on every frame the camera delivers.

    Each ``register`` adds the plugin's ``frame_handler`` as a frame
    listener (``ImagingAPI.add_frame_listener``, whose time budget and
    read-only frame it keeps), called on the camera's thread. The host
    removes it when it unloads the plugin, or when the plugin's own
    ``register`` raises.
    """

    NAMESPACE = 'live_processing'

    def __init__(self, scope: Any) -> None:
        super().__init__()
        # A plain attribute (not state-on-fan-out) because the listener
        # registry of record lives on ImagingAPI; this is just a lookup
        # channel for unregister-by-name.
        self._scope = scope

    @api(in_process=True)
    def register(self, spec: PluginSpec, frame_handler: Callable[[Frame], None]) -> None:
        """Add a listener on every frame the camera delivers.

        Args:
            spec: The plugin.
            frame_handler: Called ``frame_handler(frame)`` with each
                ``Frame``, on the camera's thread
                (``ImagingAPI.add_frame_listener``).

        Raises:
            PluginRegistrationError: ``'name_taken'``, the namespace already
                holds a plugin of that name.
            HardwareCommandRefusedError: ``'not_connected'``, no camera is
                connected; nothing is registered.
        """
        with self._lock:
            self._assert_unique(spec)
            # Forward to the canonical listener list on ImagingAPI before
            # recording the plugin: a listener the camera refuses raises
            # here, and a plugin recorded first would stay listed as loaded
            # with a handler that never runs, and refuse a retry as a
            # duplicate. The name= param surfaces in the log and the
            # auto-remove warning so L1 can identify which plugin misbehaved.
            self._scope.imaging.add_frame_listener(frame_handler, name=spec.name)
            self._entries[spec.name] = (spec, frame_handler)

    def unregister(self, name: str) -> None:
        """Remove the listener a plugin registered; nothing when it registered none.

        The host's, at unload and after a failed register(): a plugin
        never removes its own listener.
        """
        with self._lock:
            entry = self._entries.pop(name, None)
        if entry is None:
            return
        _spec, handler = entry
        self._scope.imaging.remove_frame_listener(handler)

    def _discard(self, plugin_name: str) -> None:
        # The listener is the registration here: it leaves the camera too.
        self.unregister(plugin_name)

    def names(self) -> tuple[str, ...]:
        """Return the names of all currently-registered live_processing plugins."""
        with self._lock:
            return tuple(self._entries.keys())


class PanelRegistry(_BaseNamespace):
    """Plugins' panels, described as data and drawn by the window, and their runs.

    A plugin registers one ``Panel``; whichever window LumaViewPro has draws
    it. Any client in LumaViewPro's process drives a panel's runs through
    the members here: starts a run with values, stops it, answers its
    question, reads its state and hears each change. The Qt window is one
    such client. REST does not carry them.

    One plugin run is live at a time, across every panel: the registry's
    live-run slot is the one store of which, from the start until the run's
    ``Operation`` settles. It is live work (``ScopeSession.live_work``), so
    LumaViewPro's close stops it for the close and waits for it. Runs run
    only in a session's registry; one built without a session
    (``PluginRegistry(scope)``, a plugin's own test) registers and checks
    panels and refuses a start.
    """

    NAMESPACE = 'panels'

    def __init__(
        self,
        *,
        run_starter: Callable[..., Operation] | None,
        unloaded: Callable[[str], bool],
        call: Callable[[str, str, Callable[[], object]], bool],
        record: Callable[[str, str, BaseException | None, str], None],
        failed: Callable[..., None],
    ) -> None:
        super().__init__()
        self._run_starter = run_starter
        self._unloaded = unloaded
        self._call = call
        self._record = record
        self._failed = failed
        # The one store of which plugin run is live, under the namespace's lock.
        self._live: LiveRun | None = None
        # How each panel's last run ended and what it answered, by plugin.
        self._last: dict[str, tuple[PanelRunEnd, PanelRunResult | None]] = {}
        self._listeners: list[Callable[[PanelRunState], None]] = []

    @api(in_process=True)
    def register(self, spec: PluginSpec, panel: Panel) -> None:
        """Register the plugin's panel, which the window draws; one panel per plugin.

        The description is checked here, never when it is drawn.

        Args:
            spec: The plugin.
            panel: Its panel.

        Raises:
            PluginRegistrationError: ``'name_taken'``, the plugin already
                registered a panel; ``'panel_empty'``, ``'not_a_tab'``,
                ``'tab_empty'``, ``'folded_empty'``, ``'folded_in_folded'``,
                ``'not_a_control'``, ``'key_empty'``, ``'key_taken'``,
                ``'option_repeated'``, ``'default_not_offered'`` or
                ``'default_not_a_number'``, the description is refused,
                saying where. A record built with a field of
                another type was refused as it was built
                (``ArgumentTypeRefusedError``).
        """
        refused = description_refused(panel)
        if refused is not None:
            raise PluginRegistrationError(*refused)
        with self._lock:
            self._assert_unique(spec)
            self._entries[spec.name] = (spec, panel)

    @api(in_process=True)
    @property
    def panels(self) -> tuple[tuple[str, Panel], ...]:
        """Every registered panel, as ``(plugin name, Panel)``, in the order they registered.

        Raises:
            Nothing.
        """
        with self._lock:
            return tuple((name, panel) for name, (_spec, panel) in self._entries.items())

    def _panel_of(self, plugin_name: str) -> Panel:
        with self._lock:
            entry = self._entries.get(plugin_name)
            offered = tuple(self._entries)
        if entry is None:
            raise ArgumentRefusedError(
                'not_offered', argument='plugin_name', value=plugin_name, offered=offered
            )
        return entry[1]

    @api(in_process=True, stop='Operation.stop')
    def start_run(
        self, plugin_name: str, run_name: str, values: Mapping[str, PanelValue]
    ) -> Operation[PanelRunResult]:
        """Start one of a panel's runs with its tab's values, on LumaViewPro's plugin-run worker; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The values are checked here, before anything is started; the run is
        then live until its ``Operation`` settles, and its run function is
        called on the worker. The operation is done with the ``PanelRunResult``
        the run answered, or raises how it ended: an LVP outcome the run
        raised, as itself; ``PanelRunStoppedError`` once its stop was asked
        and it returned or raised a quiet outcome; ``PluginFailedError``
        (``'panel_run'``) for anything else it raised or answered, recorded
        in the plugin's health under ``panels``. Its ``stop()`` is
        ``stop_run``'s.

        Args:
            plugin_name: The plugin whose panel it is.
            run_name: The run button's ``name``.
            values: Its tab's values by key, as a window holds them: a
                choice's option, a number box's text (or a number), a text
                box's text, a checkbox's bool. A key left out is its
                control's default.

        Returns:
            Operation[PanelRunResult]: The run's.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, no panel of that plugin,
                no run of that name, a key no control of the run's tab
                holds, a choice not among its options or a checkbox given
                other than a bool; ``'not_a_number'``, a number box's text
                spells no number, or is empty where the box has a default,
                naming the box; ``'wrong_kind'``, a text
                box given other than text. Nothing was started.
            PluginRunRefusedError: ``'plugin_run_live'``, a plugin run is
                live; ``'plugin_unloaded'``, the plugin has been unloaded;
                ``'runs_not_hosted'``, this registry runs no runs.
            SessionClosingError: ``'session_closing'``, LumaViewPro's close
                has begun, naming the run.
            PanelRunStoppedError: ``'panel_run_stopped'``, the run was
                stopped; the operation raises it, never the call.
            PluginFailedError: ``'plugin_failed'``, the run raised other than
                an LVP outcome, or answered other than a ``PanelRunResult``; the
                operation raises it, never the call.
        """
        panel = self._panel_of(plugin_name)
        tab, button = run_button_in(panel, run_name)
        checked = checked_values(tab.controls, values)
        if self._run_starter is None:
            raise PluginRunRefusedError('runs_not_hosted', plugin_name, button.label)
        live = LiveRun(
            plugin_name,
            panel.title,
            button,
            tell=self._tell,
            call=self._call,
            failed=self._failed,
        )
        with self._lock:
            held = self._live
            if held is None:
                self._live = live
        if held is not None:
            raise PluginRunRefusedError(
                'plugin_run_live',
                plugin_name,
                button.label,
                live_plugin_name=held.plugin_name,
                live_run_label=held.button.label,
            )
        # Asked once the slot is marked, as the close's refusal is: an unload
        # or a close that begins before the mark is refused here, and one
        # that begins after it finds the run in the slot and stops it.
        try:
            if self._unloaded(plugin_name):
                raise PluginRunRefusedError('plugin_unloaded', plugin_name, button.label)
            started = self._run_starter(
                self._task_of(live, PanelRunInputs(live, checked)),
                name=live.name,
                stop=lambda: live.ask_stop(closing=False),
                first=lambda: self._ended(live),
            )
        except BaseException:
            self._ended(live)
            raise
        self._tell(plugin_name)
        return started

    def _task_of(self, live: LiveRun, inputs: PanelRunInputs) -> Callable[[], PanelRunResult]:
        """The run's task on the worker: its run function called, and how it ended decided once."""

        @slow_task_budget(math.inf)
        def task() -> PanelRunResult:
            try:
                answered = live.button.run(inputs)
            except BaseException as raised:
                raise self._ending_of(live, raised) from raised
            live.result = answered if isinstance(answered, PanelRunResult) else None
            if live.stop_asked:
                live.end = PanelRunEnd.STOPPED
                raise PanelRunStoppedError(live.plugin_name, live.button.label)
            if live.result is None:
                live.end = PanelRunEnd.FAILED
                detail = f'its run returned {type(answered).__name__}, not a PanelRunResult'
                failed = PluginFailedError(live.plugin_name, 'panel_run', detail)
                self._record(live.plugin_name, 'panel_run', None, detail)
                raise failed
            live.end = PanelRunEnd.DONE
            return live.result

        # The name the plugin-run lane's line names its running task by.
        task.__name__ = live.name
        return task

    def _ending_of(self, live: LiveRun, raised: BaseException) -> BaseException:
        """What a run that raised ends with: stopped, its own LVP outcome, or the plugin's failure."""
        if live.stop_asked and isinstance(raised, (Quiet, PanelRunStoppedError)):
            live.end = PanelRunEnd.STOPPED
            if isinstance(raised, PanelRunStoppedError):
                return raised
            return PanelRunStoppedError(live.plugin_name, live.button.label)
        live.end = PanelRunEnd.FAILED
        if isinstance(raised, LumascopeError) and isinstance(raised, Exception):
            return raised
        words = str(raised) or type(raised).__name__
        self._record(live.plugin_name, 'panel_run', raised, words)
        return PluginFailedError(live.plugin_name, 'panel_run', words)

    def _ended(self, live: LiveRun) -> None:
        """Empty the slot of ``live``, keep how it ended, and tell the listeners; before its operation is done."""
        end = live.end or (PanelRunEnd.STOPPED if live.stop_asked else PanelRunEnd.FAILED)
        with self._lock:
            if self._live is live:
                self._live = None
            self._last[live.plugin_name] = (end, live.result)
        self._tell(live.plugin_name)

    @api(in_process=True, is_stop=True)
    def stop_run(self, plugin_name: str) -> None:
        """Stop the plugin's live run, whoever started it; only asks, and the run ends through its own exit.

        Does nothing when none of the plugin's runs is live.

        Args:
            plugin_name: The plugin whose run to stop.

        Raises:
            Nothing.
        """
        with self._lock:
            live = self._live
        if live is not None and live.plugin_name == plugin_name:
            live.ask_stop(closing=False)

    def _stop_for_press(self) -> None:
        """A press of STOP, from any client: the live run asked to stop as its panel's Stop asks it, whichever plugin's.

        The session's press listener (``MotionAPI.add_stop_press_listener``).
        Only asks, so the STOP it is told before is never held behind it.
        """
        with self._lock:
            live = self._live
        if live is not None:
            live.ask_stop(closing=False)

    def live_run_named(self) -> str | None:
        """The live run as the session's live work names it, its panel's title and its label; None when none is live."""
        with self._lock:
            live = self._live
        return None if live is None else live.shown_name

    def _stop_runs(self, plugin_name: str) -> None:
        """Stop the plugin's live run for LumaViewPro's close: the plugin's unload."""
        with self._lock:
            live = self._live
        if live is not None and live.plugin_name == plugin_name:
            live.ask_stop(closing=True)

    @api(in_process=True)
    def answer(self, plugin_name: str, question_id: int, yes: bool) -> None:
        """Answer the question the plugin's live run is waiting on.

        An answer naming a question no longer open (answered, or taken down
        by a stop) is ignored, so a late click never answers the next one.

        Args:
            plugin_name: The plugin whose run asked.
            question_id: The question's ``PanelQuestion.question_id``.
            yes: True for yes.

        Raises:
            Nothing.
        """
        with self._lock:
            live = self._live
        if live is not None and live.plugin_name == plugin_name:
            live.answer(question_id, yes)

    @api(in_process=True, reads=True)
    def panel_state(self, plugin_name: str) -> PanelRunState:
        """The plugin's panel's runs, read now: its live run, and how its last run ended.

        Args:
            plugin_name: The plugin whose panel it is.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, no panel of that plugin.
        """
        self._panel_of(plugin_name)
        return self._state_of(plugin_name)

    def _state_of(self, plugin_name: str) -> PanelRunState:
        with self._lock:
            live = (
                self._live
                if self._live is not None and self._live.plugin_name == plugin_name
                else None
            )
            last_end, last_result = self._last.get(plugin_name, (None, None))
        if live is None:
            return PanelRunState(
                plugin_name=plugin_name, last_end=last_end, last_result=last_result
            )
        return PanelRunState(
            plugin_name=plugin_name,
            run_name=live.button.name,
            run_label=live.button.label,
            progress_pct=live.progress_pct,
            status=live.status,
            is_stopping=live.stop_asked,
            question=live.question,
            last_end=last_end,
            last_result=last_result,
        )

    @api(in_process=True, event=PanelRunState)
    def add_panel_state_listener(self, listener: Callable[[PanelRunState], None]) -> None:
        """Tell ``listener`` each change of any panel's runs, with that panel's ``PanelRunState``.

        Told on the thread that made the change -- the run's worker, or the
        thread that asked its stop -- so a window posts it to its own
        thread and never waits. Two threads can change a run at once, and
        the older state may then be told last: read ``panel_state`` for the
        current one. A listener that raises is reported, and the rest are
        told.

        Args:
            listener: ``callable(state: PanelRunState)``

        Raises:
            Nothing.
        """
        with self._lock:
            self._listeners.append(listener)

    @api(in_process=True)
    def remove_panel_state_listener(self, listener: Callable[[PanelRunState], None]) -> None:
        """Stop telling ``listener``; a listener never added is a no-op.

        Args:
            listener: The callable ``add_panel_state_listener`` registered.

        Raises:
            Nothing.
        """
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _tell(self, plugin_name: str) -> None:
        state = self._state_of(plugin_name)
        with self._lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            notifications.reported(lambda listener=listener: listener(state), category='Plugins')


class RESTRegistry(_BaseNamespace):
    """REST endpoint plugins: the namespace is reserved, and takes no routes in this release.

    A plugin cannot add REST routes yet: a registration is refused, so a
    route a plugin expects to serve is never silently missing.
    """

    NAMESPACE = 'rest'

    def register(self, spec: PluginSpec, router: Any) -> None:
        raise PluginRegistrationError(
            'rest_namespace_reserved',
            'ctx.plugins.rest is reserved, and a plugin cannot add REST routes '
            'in this release. Serve what the plugin needs through '
            'post_processing, live_processing or ui.',
        )


# ---------------------------------------------------------------------------
# Top-level registry container
# ---------------------------------------------------------------------------


@api_fields('panels', 'post_processing', 'live_processing')
@host_wiring('ui', 'attribute_exception', 'record_runtime_error', 'call_plugin')
class PluginRegistry:
    """The namespaces a plugin registers in: the session's ``plugins``.

    ``rest`` is reserved and not published: a plugin cannot add REST routes
    in this release, and a registration there is refused. A plugin cannot
    add a widget of its own either: its place in the window is its panel,
    described as data (``panels``) and drawn by the window.

    Attributes:
        panels: Panels, described as data and drawn by the window, and
            their runs.
        post_processing: Processors of saved files.
        live_processing: Listeners on every frame the camera delivers.

    Built as ``PluginRegistry(scope)``, with the scope whose camera the
    live-processing listeners listen to. A plugin's own test builds one to
    run its ``register`` against the production registry: with a simulated
    session's ``scope``, or with None for a plugin that registers no frame
    listener, since only ``live_processing`` reaches the scope. Such a
    registry registers and checks panels and runs none; the session builds
    its own with the starter its panels' runs run through.

    The session builds it when its host asks for plugins
    (``ScopeSession.create``'s ``plugins``) and loads every installed plugin into
    it; the plugins are unloaded in reverse order when the host asks
    (``ScopeSession.unload_plugins``) or the session shuts down.
    """

    panels: PanelRegistry
    ui: UIRegistry
    post_processing: PostProcessingRegistry
    live_processing: LiveProcessingRegistry
    rest: RESTRegistry

    def __init__(self, scope: Any, *, run_starter: Callable[..., Operation] | None = None) -> None:
        self.panels = PanelRegistry(
            run_starter=run_starter,
            unloaded=self._is_unloaded,
            call=self.call_plugin,
            record=self._record_runtime_failure,
            failed=self.record_runtime_error,
        )
        if run_starter is not None:
            # A press of STOP, from any client, stops a plugin's live run, as
            # it ends a protocol run and a manual recording. Only a registry
            # that runs anything listens: the session's, built once.
            scope.motion.add_stop_press_listener(self.panels._stop_for_press)
        self.ui = UIRegistry()
        self.post_processing = PostProcessingRegistry(failed=self.record_runtime_error)
        self.live_processing = LiveProcessingRegistry(scope)
        self.rest = RESTRegistry()
        self._loaded_plugins: list[tuple[str, Any]] = []  # (name, module)
        self._loaded_lock = threading.Lock()
        # The plugins unload() has unregistered, under the same lock: a run's
        # processors that arrive after it are not run, and each is reported
        # as skipped rather than dropped without a word.
        self._unloaded: set[str] = set()
        self._not_loaded: list[PluginNotLoaded] = []
        # Set by the first load(), under the same lock: neither the loaded
        # list (emptied by unload) nor not_loaded (empty when every plugin
        # loads) can tell that discovery has run.
        self._load_begun = False
        # Recorded by this discovery and not yet reported, each with the
        # plugin's own exception: load() reports them together when it ends.
        self._unreported: list[tuple[PluginNotLoaded, BaseException | None]] = []

    def _track(self, name: str, module: Any) -> None:
        with self._loaded_lock:
            self._loaded_plugins.append((name, module))

    def _is_unloaded(self, name: str) -> bool:
        with self._loaded_lock:
            return name in self._unloaded

    def _drain(self) -> list[tuple[str, Any]]:
        with self._loaded_lock:
            out = list(self._loaded_plugins)
            self._loaded_plugins.clear()
            self._unloaded.update(name for name, _module in out)
        return out

    def attribute_exception(self, exc_tb) -> str | None:
        """Name the loaded plugin whose code appears in a traceback, or None.

        Walks the traceback frames and matches each frame's file against
        the package directory of every loaded plugin module. Used by the
        app-level crash guard to contain plugin exceptions (popup + log,
        app continues) instead of letting them take down the host --
        plugins are separately versioned and may not be ours to fix, so
        the host cannot assume their handlers are safe.

        Args:
            exc_tb: A traceback object (``sys.exc_info()[2]``).

        Returns:
            str | None: The plugin name when any traceback frame lives
                under a loaded plugin's package directory; None when the
                exception is not attributable to plugin code.
        """
        import os
        import traceback

        with self._loaded_lock:
            roots = []
            for name, module in self._loaded_plugins:
                module_file = getattr(module, '__file__', None)
                if module_file:
                    roots.append((name, os.path.dirname(os.path.abspath(module_file))))
        if not roots:
            return None
        try:
            frames = traceback.extract_tb(exc_tb)
        except Exception:
            return None
        for frame in frames:
            frame_path = os.path.abspath(frame.filename)
            for name, root in roots:
                if frame_path.startswith(root + os.sep):
                    return name
        return None

    def record_load_failure(
        self, name: str, version: str, message: str, cause: BaseException | None = None
    ) -> None:
        """Record that a plugin did not load, for the discovery's one report.

        The one place a load failure is recorded, so no path that drops a
        plugin can keep it without telling anyone: ``load()`` reports every
        failure recorded here as one outcome when discovery ends. The record
        is kept in ``not_loaded()``.

        Args:
            name: The plugin's name, or its entry point's when it has no spec.
            version: The plugin's version, or '' when it is not known.
            message: Why it did not load, in words a person can act on.
            cause: The plugin's own exception, when there is one; its
                traceback is carried into the one log record.
        """
        record = PluginNotLoaded(name, version, message)
        with self._loaded_lock:
            self._not_loaded.append(record)
            self._unreported.append((record, cause))

    def _report_not_loaded(self) -> None:
        """Report every load failure recorded since the last report, as one outcome.

        One, not one per plugin: the reporter merges notices that share a
        title within its window, so plugins failing together would show as
        the first of them alone. Every plugin's own exception is chained, so
        the one log record carries each traceback.
        """
        with self._loaded_lock:
            unreported, self._unreported = self._unreported, []
        if not unreported:
            return
        outcome = PluginNotLoadedError([record for record, _ in unreported])
        causes = [cause for _, cause in unreported if cause is not None]
        if causes:
            outcome.__cause__ = BaseExceptionGroup('the plugins that did not load', causes)
        notifications.report_outcome(outcome, solicited=False, category='Plugins')

    def record_runtime_error(
        self,
        name: str,
        hook: str,
        exc: BaseException | None = None,
        detail: str = '',
    ) -> None:
        """Record that a loaded plugin failed while the host called it, and report it.

        Plugins do not call this. The host catches a plugin's failure and
        feeds it through here, the one place it becomes an outcome, so every
        such failure is both kept for diagnostics and told to the person.
        The report does not depend on the plugin having registered into a
        namespace; the record does, in the namespace the hook belongs to.

        Args:
            name: The plugin that failed.
            hook: What the host was calling it for.
            exc: The exception the plugin raised, or None when it failed
                by what it returned.
            detail: The plugin's own account, when it gave one.
        """
        self._record_runtime_failure(name, hook, exc, detail)
        outcome = PluginFailedError(name, hook, detail)
        outcome.__cause__ = exc
        notifications.report_outcome(outcome, solicited=False, category='Plugins')

    def call_plugin(self, name: str, hook: str, call: Callable[[], object]) -> bool:
        """Run a plugin's code the host calls for ``hook``; its raise is the plugin's failure. True when it returned.

        The one routine for plugin code whose raise nobody waits for: a
        panel's facts read, a run's stop callback. What it raises is kept in
        the plugin's health under the hook's namespace and reported once, as
        ``PluginFailedError`` chained from it, through the one reporter
        (``NotificationCenter.reported``).
        """
        return notifications.reported(
            lambda: self._as_the_plugins_failure(name, hook, call), category='Plugins'
        )

    def _as_the_plugins_failure(self, name: str, hook: str, call: Callable[[], object]) -> None:
        try:
            call()
        except Exception as raised:
            self._record_runtime_failure(name, hook, raised)
            raise PluginFailedError(name, hook) from raised

    def _record_runtime_failure(
        self, name: str, hook: str, exc: BaseException | None = None, detail: str = ''
    ) -> None:
        """Keep a plugin's failure in its namespace's health, reporting nothing.

        ``record_runtime_error``'s record, and the whole of it for a failure
        reported by another route: a panel run's, reported once as the end
        of its ``Operation``. The namespace is the hook's own when it holds
        the plugin, so a plugin in two namespaces has each failure where it
        happened; else the first namespace that holds it, so no namespace
        lists a plugin it does not hold; a plugin in none is recorded
        nowhere.
        """
        ns = self._namespace_of(name, hook)
        if ns is not None:
            ns._record_runtime_error(
                name,
                hook,
                type(exc).__name__ if exc is not None else '',
                detail or (str(exc) if exc is not None else ''),
            )

    def not_loaded(self) -> tuple[PluginNotLoaded, ...]:
        """The plugins that did not load, in the order they were found, for tech-support reports."""
        with self._loaded_lock:
            return tuple(self._not_loaded)

    def health(self) -> PluginHealth:
        """Every namespace's health and the plugins that did not load, in one snapshot."""
        return PluginHealth(namespaces=self.all_health(), not_loaded=self.not_loaded())

    def all_health(self) -> tuple[NamespaceHealth, ...]:
        """Return per-namespace health snapshots for tech-support reports."""
        return tuple(ns.health() for ns in self._namespaces())

    def load(self, host: Any, host_version: str, *, no_engineering: bool) -> None:
        """Discover the installed plugins, then the built-ins, and register each.

        Entry points (group 'lvp.plugins') go first and the built-ins after
        them, so an installed package claiming a built-in's name keeps it and
        the built-in is the one reported as not loaded. Each plugin's
        register(host) is wrapped; a plugin that does not load, for any
        reason, is recorded and the rest still load; every one recorded is
        reported together, once, when discovery ends.

        Args:
            host: The session hosting the plugins, handed to each plugin as
                its ctx.
            host_version: This LumaViewPro's version, checked against each
                plugin's requires_lvp_version.
            no_engineering: The host's word that the engineering plugin is
                left out before it is imported: not checked, not
                registered, not reported.

        Raises:
            AlreadyStartedError: ``'plugins_loaded'``, this registry already
                loaded its plugins, even if they have since been unloaded: a
                second discovery would register every plugin again.
        """
        from _lumascope.modules.plugins.builtin import BUILTIN_PLUGINS

        with self._loaded_lock:
            if self._load_begun:
                raise AlreadyStartedError(
                    'plugins_loaded',
                    'This session already loaded its plugins; it loads them once.',
                )
            self._load_begun = True

        discovered = list(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))
        count = 0
        # Reported in a finally: a discovery that stops partway still tells
        # the person what it had found would not load.
        try:
            for ep in discovered:
                ep_name = getattr(ep, 'name', '<unknown>')
                if ep_name == ENGINEERING_PLUGIN and no_engineering:
                    logger.info(f'[Plugins ] {ep_name} left out: the host passed no_engineering')
                    continue
                try:
                    module = ep.load()
                except Exception as e:
                    self.record_load_failure(
                        ep_name, '', f'it could not be imported ({type(e).__name__}: {e})', e
                    )
                    continue
                count += self._load_one(module, ep_name, host, host_version)
            for module in BUILTIN_PLUGINS:
                count += self._load_one(module, module.__name__, host, host_version)
            logger.info(f'[Plugins ] discovery complete -- {count} loaded')
        finally:
            self._report_not_loaded()

    def _load_one(self, module: Any, found_as: str, host: Any, host_version: str) -> int:
        """Register one plugin module with *host*; 1 if it loaded, 0 if not."""
        refused = why_not_taken(module, found_as, host_version)
        if refused is not None:
            spec = _extract_spec(module)
            name, version = (found_as, '') if spec is None else (spec.name, spec.version)
            self.record_load_failure(name, version, refused)
            return 0
        spec = module.spec

        held_before = [ns for ns in self._namespaces() if spec.name in ns._entries]
        try:
            module.register(host)
        except Exception as e:
            self.record_load_failure(
                spec.name, spec.version, f'its register() raised {type(e).__name__}: {e}', e
            )
            # A plugin that did not load has nothing registered: what it
            # registered before the raise is taken back here, whatever its
            # own unregister does. A namespace that held the name before the
            # call holds another plugin's registration, which stays.
            for ns in self._namespaces():
                if ns not in held_before:
                    ns._discard(spec.name)
            # Give the plugin a chance to clean up partial state.
            unregister_fn = getattr(module, 'unregister', None)
            if callable(unregister_fn):
                try:
                    unregister_fn(host)
                except Exception:
                    logger.warning(
                        f'[Plugins ] {spec.name}: unregister after failed register also failed',
                        exc_info=True,
                    )
            return 0

        self._track(spec.name, module)
        logger.info(f'[Plugins ] {spec.name} v{spec.version} loaded')
        return 1

    def unload(self, host: Any) -> None:
        """Unload every loaded plugin, last loaded first.

        Each plugin's frame listener is removed from the camera and its
        panel's live run is stopped for the close, then its
        unregister(host) is called for its own cleanup. The listener is the
        one registration that calls plugin code unbidden: a processor of an
        unloaded plugin is skipped and reported by the run that reaches it,
        and the host tears the widgets down at its close.

        The list is emptied first, so a second call unregisters nothing.
        A plugin's unregister failure is logged at WARNING and the rest are
        still unloaded: unloading is part of a close, which must finish.
        """
        for name, module in reversed(self._drain()):
            self.live_processing.unregister(name)
            # Every plugin's, before its unregister is looked up: the plugin
            # that forgot its run is the one with no unregister.
            self.panels._stop_runs(name)
            unregister_fn = getattr(module, 'unregister', None)
            if not callable(unregister_fn):
                continue
            try:
                unregister_fn(host)
                logger.info(f'[Plugins ] {name}: unregister complete')
            except Exception:
                logger.warning(f'[Plugins ] {name}: unregister failed', exc_info=True)

    def has_protocol_complete_processors(self) -> bool:
        """Whether any plugin opted in to run at a protocol's end, one unloaded since included.

        An unloaded one's processor is not run, and is told as skipped.
        """
        return any(
            spec.auto_run_on_protocol_complete for spec, _ in self.post_processing.handlers()
        )

    def run_protocol_complete_processors(
        self,
        input_dir: str,
        manifest: dict,
        files: FilesOutcome,
    ) -> None:
        """Invoke every post_processing plugin that opted in via
        PluginSpec.auto_run_on_protocol_complete=True.

        Called once per Full Protocol run, after all its output files are
        written and its hyperstack build has ended. ``files`` is the run's
        write outcome; on ``INCOMPLETE`` -- some images are not on disk
        -- nothing runs, since a plugin reading the folder as whole would
        build from a partial one. Only a loaded plugin's processor runs: one
        unloaded since is not handed the folder -- the session's close
        unloads plugins first -- and is reported as skipped,
        naming the run (``PluginProcessorSkippedError``). Each plugin's
        processor runs in turn, writing into its own folder inside
        ``input_dir``, named for the plugin and made before the call. A
        folder that cannot be made, or a processor that raises, returns
        something other than a ProcessorResult, or returns one that reports
        failure, is recorded and reported, and does not block the others. A success is logged at
        INFO with what it made: the count of its outputs and their common
        folder, since a plate's stitch makes thousands of files. Never raises.
        """
        if files != FilesOutcome.WRITTEN:
            logger.warning(
                f"[Plugins ] Post-processing auto-run skipped for {input_dir}: the run's "
                f'images were not all written ({files})'
            )
            return
        with self._loaded_lock:
            loaded = {name for name, _module in self._loaded_plugins}
            unloaded = set(self._unloaded)
        for spec, processor in self.post_processing.handlers():
            if not spec.auto_run_on_protocol_complete:
                continue
            if spec.name not in loaded:
                if spec.name in unloaded:
                    notifications.report_outcome(
                        PluginProcessorSkippedError(
                            spec.name, manifest.get('protocol_name') or input_dir, input_dir
                        ),
                        solicited=False,
                        category='Plugins',
                    )
                continue
            try:
                output_dir = os.path.join(input_dir, spec.name)
                os.makedirs(output_dir, exist_ok=True)
                result = processor(input_dir, manifest, output_dir)
            except Exception as e:
                self.record_runtime_error(spec.name, 'auto_run_on_protocol_complete', e)
                continue
            if not isinstance(result, ProcessorResult):
                self.record_runtime_error(
                    spec.name,
                    'auto_run_on_protocol_complete',
                    detail=f'its processor returned {type(result).__name__}, not a ProcessorResult',
                )
                continue
            if result.success:
                logger.info(
                    f'[Plugins ] {spec.name} auto-run succeeded: {result.message} '
                    f'({_what_it_made(result.outputs)})'
                )
            else:
                self.record_runtime_error(
                    spec.name, 'auto_run_on_protocol_complete', detail=result.message
                )

    def processor_run(
        self, plugin_name: str, values: Mapping[str, PanelValue]
    ) -> Callable[..., ProcessorResult]:
        """The plugin's ``PostProcessor`` ready to run with ``values``, judged now; ``PostProcessingAPI`` puts it on its lane.

        What is answered is called ``run(input_folder, output_folder,
        on_progress=..., stop_requested=...)`` and ends as
        ``_end_of_processor`` decides.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, no ``PostProcessor`` of
                that plugin; and ``checked_values``'s, for the values.
            PluginRunRefusedError: ``'plugin_unloaded'``, the plugin has been
                unloaded.
        """
        offered = self.post_processing.described()
        if plugin_name not in offered:
            raise ArgumentRefusedError(
                'not_offered', argument='plugin_name', value=plugin_name, offered=tuple(offered)
            )
        processor = offered[plugin_name]
        checked = checked_values(processor.controls, values)
        if self._is_unloaded(plugin_name):
            raise PluginRunRefusedError('plugin_unloaded', plugin_name, processor.title)

        def run(
            input_folder: pathlib.Path,
            output_folder: pathlib.Path,
            *,
            on_progress: Callable[[float, str | None], None],
            stop_requested: Callable[[], bool],
        ) -> ProcessorResult:
            inputs = self.post_processing.inputs_of(
                plugin_name,
                input_folder=input_folder,
                output_folder=output_folder,
                manifest={},
                values=checked,
                on_progress=on_progress,
                stop_requested=stop_requested,
            )
            return self._end_of_processor(plugin_name, processor, inputs)

        return run

    def _end_of_processor(
        self, plugin_name: str, processor: PostProcessor, inputs: ProcessorInputs
    ) -> ProcessorResult:
        """Run the processor and decide once how it ended, a failure first.

        A failure is never told as the stop that was asked before it. What
        was made is read from the output folder: a raise answers nothing.

        Raises:
            PluginFailedError: ``'plugin_failed'``, for hook ``processor``:
                it answered a failure or other than a ``ProcessorResult``, or
                raised other than an LVP outcome. Kept in the plugin's
                health, and told by whoever asked for the run.
            PostProcessingStoppedError: ``'stopped'``, its stop was asked,
                and it answered a success or raised a quiet outcome.
            LumascopeError: The LVP outcome it raised, as itself.
        """
        raised = answered = None
        try:
            answered = processor.process(inputs)
        except BaseException as e:
            raised = e
        was_stopped = inputs.is_stopping
        made = _files_under(inputs.output_folder)
        stopped = PostProcessingStoppedError(
            operation=PostProcessingOperation.PLUGIN_PROCESSING,
            produced_paths=map(str, made),
            output_folder=str(inputs.output_folder),
        )
        if was_stopped and isinstance(raised, Quiet):
            raise stopped from raised
        if isinstance(raised, LumascopeError) and isinstance(raised, Exception):
            raise raised
        why = _why_it_failed(raised, answered)
        if why is not None:
            self._record_runtime_failure(plugin_name, 'processor', raised, why)
            raise PluginFailedError(
                plugin_name,
                'processor',
                why,
                files_left=len(made),
                left_in=str(inputs.output_folder),
                then_stopped=was_stopped,
            ) from raised
        if was_stopped:
            raise stopped
        return answered

    def _namespaces(self) -> tuple[_BaseNamespace, ...]:
        return (self.panels, self.ui, self.post_processing, self.live_processing, self.rest)

    def _namespace_of(self, plugin_name: str, hook: str) -> _BaseNamespace | None:
        """The namespace a hook's failure is recorded in: the hook's own, else the first holding the plugin."""
        own = _HOOK_NAMESPACES.get(hook)
        holding = [ns for ns in self._namespaces() if plugin_name in ns._entries]
        for ns in holding:
            if own == ns.NAMESPACE:
                return ns
        return holding[0] if holding else None


# The namespace each hook the host calls a plugin through belongs to. A
# hook not here (``unregister``) belongs to none.
_HOOK_NAMESPACES = {
    'facts': PanelRegistry.NAMESPACE,
    'panel_run': PanelRegistry.NAMESPACE,
    'on_stop': PanelRegistry.NAMESPACE,
    'progress': PanelRegistry.NAMESPACE,
    'mount': UIRegistry.NAMESPACE,
    'ui_event': UIRegistry.NAMESPACE,
    'auto_run_on_protocol_complete': PostProcessingRegistry.NAMESPACE,
    'processor': PostProcessingRegistry.NAMESPACE,
    'processor_progress': PostProcessingRegistry.NAMESPACE,
}


def _files_under(folder: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Every file in ``folder`` and the folders inside it, in order; none when the plugin removed it."""
    return tuple(
        sorted(pathlib.Path(root, name) for root, _, names in os.walk(folder) for name in names)
    )


def _why_it_failed(raised: BaseException | None, answered: object) -> str | None:
    """A processor's failure in its plugin's words, '' when it gave none; None when it succeeded."""
    if raised is not None:
        return str(raised) or type(raised).__name__
    if not isinstance(answered, ProcessorResult):
        return f'its processor returned {type(answered).__name__}, not a ProcessorResult'
    return None if answered.success else answered.message


def _what_it_made(outputs: tuple[FilePath, ...]) -> str:
    """A processor's outputs in a few words: how many, and the folder they share.

    Read from the paths as text, so outputs on two drives, or a relative
    path among them, cannot make the success log raise.
    """
    if not outputs:
        return 'no files'
    folders = [os.path.dirname(str(output)) + os.sep for output in outputs]
    shared = os.path.commonprefix(folders).rpartition(os.sep)[0]  # noqa: RUF071 -- commonpath raises on two drives
    return f'{len(outputs)} file(s) in {shared or "more than one folder"}'


# ---------------------------------------------------------------------------
# Version compatibility
# ---------------------------------------------------------------------------


_LEADING_RELEASE_RE = re.compile(r'^\d+\.\d+\.\d+')


def _leading_release(host: str) -> Version | None:
    """The host's version as its leading release: '4.0.0-beta8' -> 4.0.0.

    version.txt's first line is not PEP 440 (it carries labels and
    timestamps, '4.0.0-beta (2026-03-19 08:58)'), so only its release is
    read.
    """
    m = _LEADING_RELEASE_RE.match(host.strip())
    return Version(m.group(0)) if m else None


def is_version_compatible(requires: str, host: str) -> bool:
    """Whether the host meets a plugin's requires_lvp_version.

    The requirement is a PEP 440 version specifier ('~=4.0.0' is 4.0.x);
    the host is compared by its leading release. A requirement that is not
    a specifier, or holds none ('', ','), and a host with no leading
    release answer False, so the plugin is refused visibly rather than
    loaded on every version.
    """
    try:
        wanted = SpecifierSet(requires)
    except InvalidSpecifier:
        return False
    have = _leading_release(host)
    if len(wanted) == 0 or have is None:
        return False
    return have in wanted


# ---------------------------------------------------------------------------
# Discovery + loading
# ---------------------------------------------------------------------------


def why_not_taken(module: Any, found_as: str, host_version: str) -> str | None:
    """Why this LumaViewPro does not take a plugin; None when it does.

    Judged from the imported module alone, with no session and nothing
    registered, so an installer's build asks it of the plugin it is about to
    carry and refuses in the words a person would read at startup.

    Args:
        module: The plugin's imported module.
        found_as: The name it was found by, its entry point's.
        host_version: This LumaViewPro's version, checked against the
            plugin's requires_lvp_version.
    """
    spec = _extract_spec(module)
    if spec is None:
        # Every version of a known plugin at or above its minimum declares
        # a spec, so a known one without it is older than the minimum: the
        # person is told to update it, not that it is no plugin at all.
        minimum = MINIMUM_PLUGIN_VERSIONS.get(found_as)
        if minimum is not None:
            return f'it is older than the {minimum} this LumaViewPro needs'
        return 'it has no module-level PluginSpec, so it is not a LumaViewPro plugin'

    minimum = MINIMUM_PLUGIN_VERSIONS.get(spec.name)
    if minimum is not None:
        try:
            have = Version(spec.version)
        except InvalidVersion:
            return (
                f"its version '{spec.version}' cannot be read, and this "
                f'LumaViewPro needs {minimum} or later'
            )
        if have < Version(minimum):
            return f'version {spec.version} is older than the {minimum} this LumaViewPro needs'

    if not is_version_compatible(spec.requires_lvp_version, host_version):
        return (
            f'version {spec.version} needs LumaViewPro {spec.requires_lvp_version}, '
            f'and this is {host_version}'
        )

    needed = getattr(module, 'PLUGIN_API_LEVEL_NEEDED', None)
    if needed is not None:
        if not is_integer_number(needed):
            return f'its PLUGIN_API_LEVEL_NEEDED is {needed!r}, which is not a whole number'
        if needed > PLUGIN_API_LEVEL:
            return (
                f'it needs plugin API level {needed}, and this LumaViewPro has {PLUGIN_API_LEVEL}'
            )

    if not callable(getattr(module, 'register', None)):
        return 'it has no register(ctx) function'
    return None


def _extract_spec(module: Any) -> PluginSpec | None:
    """Plugins expose a module-level 'spec' attribute."""
    spec = getattr(module, 'spec', None)
    if isinstance(spec, PluginSpec):
        return spec
    return None
