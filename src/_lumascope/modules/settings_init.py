# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
import copy
import os
import json
import logging
import pathlib
import time
from collections.abc import Callable
from typing import ClassVar

from _lumascope.lib.real_numbers import is_integer_number
from _lumascope.lib.lumascope_error import Fault, RefusalCause
from _lumascope.modules import labware_loader
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    InstallationFileError,
    SettingsFileNotReplacedError,
)
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.path_utils import read_installation_file, resolve_data_file
from _lumascope.modules.python_values import python_values

# A setting's value: what one leaf of the settings file holds.
type SettingValue = str | int | float | bool | list | dict | None

debug_setting = None

# Which file load_debug_setting() actually read debug_mode from
# (current.json or settings.json basename), so the startup banner can
# state the source. Editing the wrong file is a common confusion -- the
# live value comes from current.json once it exists, not settings.json.
debug_setting_source = None

# Required top-level keys that must exist in a valid settings file.
# Missing keys cause hard-to-debug runtime errors downstream.
_REQUIRED_SETTINGS_KEYS = frozenset(
    {
        'microscope',
        'live_folder',
        'frame',
    }
)


class SettingsFileError(Fault, ValueError):
    """A settings file exists but could not be turned into a settings dict."""

    # A ValueError on purpose: load_lvp_settings routes a bad current.json to
    # the shipped template by catching (JSONDecodeError, ValueError), and a
    # sibling of that family would escape the catch and turn every
    # recoverable failure into a startup crash.

    causes: ClassVar[dict[str, RefusalCause | None]] = {'settings_file_unreadable': None}
    title = 'Settings File Unreadable'
    person_words = (
        'A settings file is damaged or not in the shape LumaViewPro reads. Please send '
        'a support report, which names the file.'
    )


# Every setting path a release renamed, as (old dotted path, new dotted
# path), moved in this order, so a name renamed twice is a row for each
# rename and a file of any release reaches the running one's names. A path
# starting ``*.`` is under a channel's block, whatever the channel is
# called; every other path is from the top of the file. Renaming a setting
# is a row here.
_RENAMED_PATHS = (
    # A channel's illumination and exposure, named for their units when the
    # store became the L2 API surface.
    ('*.ill_ma', '*.illumination_ma'),
    ('*.exp_ms', '*.exposure_ms'),
    # A channel's settings, each its ChannelSettings field's name; the
    # recording's length and the stimulation flattened out of their dicts,
    # which go whole at load (``_RETIRED_PATHS``).
    ('*.sum', '*.frames_summed'),
    ('*.focus', '*.focus_z_um'),
    ('*.composite_brightness_threshold', '*.composite_brightness_threshold_pct'),
    ('*.video_config.duration', '*.video_duration_s'),
    ('*.stim_config.enabled', '*.stim_enabled'),
    ('*.stim_config.illumination', '*.stim_config.illumination_ma'),
    ('*.stim_config.illumination_ma', '*.stim_illumination_ma'),
    ('*.stim_config.frequency', '*.stim_frequency_hz'),
    ('*.stim_config.pulse_width', '*.stim_pulse_width_ms'),
    ('*.stim_config.pulse_count', '*.stim_pulse_count'),
    # The blocks' settings, each named for its unit.
    ('video.max_duration_seconds', 'video.max_duration_s'),
    ('protocol.period', 'protocol.period_min'),
    ('protocol.period_min', 'protocol.period_minutes'),
    ('protocol.duration', 'protocol.duration_h'),
    ('protocol.duration_h', 'protocol.duration_hours'),
    ('zstack.range', 'zstack.range_um'),
    ('zstack.step_size', 'zstack.step_size_um'),
    ('tiling_overlap_percent', 'tiling_overlap_pct'),
    # Auto-gain's settings, in the live view and a run alike, one block of
    # their own; the exposure ceilings a sub-block, read by kind whole.
    ('protocol.autogain', 'auto_gain'),
    ('ag_ae_max_exposure_ms', 'auto_gain.max_exposure_ms'),
    # A run's image format, named for the run that saves in it.
    ('image_output_format.sequenced', 'image_output_format.run'),
)


def _move_renamed_paths(settings_dict: dict, *, channels: bool) -> bool:
    """Move each ``_RENAMED_PATHS`` setting ``settings_dict`` holds to its new path.

    ``channels`` picks the stage: the ``*.`` rows, under every top-level
    block, or the rest, from the top.

    ASSIGNS rather than setdefault, and that is the whole point. A build
    carrying a row never WRITES its old path, so finding one proves an
    older build wrote this file more recently than whatever value sits at
    the new path -- which happens when a user downgrades, changes a value,
    and upgrades again. Keeping the value at the new path would silently
    discard the edit they just made.

    Returns:
        True when at least one setting was moved.
    """
    moved = False
    for old, new in _RENAMED_PATHS:
        if old.startswith('*.') != channels:
            continue
        if channels:
            holders = [block for block in settings_dict.values() if isinstance(block, dict)]
            old, new = old[2:], new[2:]
        else:
            holders = [settings_dict]
        for holder in holders:
            if _move_one_path(holder, old, new):
                moved = True
    return moved


def _move_one_path(holder: dict, old: str, new: str) -> bool:
    """Move the setting at dotted path ``old`` under ``holder`` to ``new``; False when it holds none."""
    *parents, leaf = old.split('.')
    source = holder
    for segment in parents:
        source = source.get(segment) if isinstance(source, dict) else None
    if not isinstance(source, dict) or leaf not in source:
        return False
    value = source.pop(leaf)
    *parents, leaf = new.split('.')
    target = holder
    for segment in parents:
        target = target.setdefault(segment, {})
    target[leaf] = value
    return True


def migrate_channel_key_names_dict(settings_dict: dict) -> bool:
    """Carry each channel's renamed settings to their new names: the ``*.`` rows of ``_RENAMED_PATHS``.

    The storage dict is the L2 API surface, so its keys are the names
    callers write: each a ``ChannelSettings`` field's name.

    Must run before the settings.json default-merge: the merge only ADDS
    missing keys, so without this fold an install carrying ill_ma = 150
    would get the shipped illumination_ma = 5.0 merged in beside it and
    come up on the default while the real value sat unread. And before the
    validation's required keys and the focus retirement, which read the
    new names.

    Channels are found by SHAPE, not by importing get_channels: this runs during
    logger bootstrap, where importing _lumascope.modules.common_utils raises
    `cannot import name 'get_channels' from partially initialized module`.

    Returns:
        True when at least one key was moved.
    """
    return _move_renamed_paths(settings_dict, channels=True)


def read_settings_json(
    path: str, logger: logging.Logger | None = None
) -> tuple[dict, list[tuple[str, object, object]]]:
    """Open and parse one settings file. THE one place these files are read.

    Every reader of `current.json` / `settings.json` goes through here so
    that "what counts as an unusable settings file" is decided once. What
    each caller DOES about it still belongs to the caller -- they disagree
    for good reasons (the bootstrap readers try the next file, the report
    generator falls back to other directories, the GUI asks the user), so
    this classifies and they choose.

    Read as UTF-8 on every platform, as `path_utils.write_whole`
    writes it. Every file LVP writes is ASCII anyway (`json.dump` escapes
    non-ASCII), so only a hand edit saved in another encoding fails to
    decode, and it is refused as any unreadable file is: never decoded a
    second way.

    `logger` is optional because `load_debug_setting` runs during logger
    bootstrap, before there is a logger to pass.

    A key written twice in one object (a hand edit) keeps its last value,
    as JSON readers do, and is returned with the value it dropped, so the
    load can tell it: an installation file holding one is refused
    (``path_utils.read_installation_file``), but these settings are the
    person's, and the rest of them is good.

    Returns:
        The settings, and ``(path, dropped, kept)`` for each key written
        twice: its dotted path, a value the file held for it before the
        last, and the last.

    Raises:
        FileNotFoundError: passed through untouched. Callers distinguish
            "no file" from "bad file" -- a missing file is normal on a
            fresh install, and at least one caller catches exactly this
            type to substitute an empty config.
        SettingsFileError: the file exists but did not yield a settings
            dict -- unparseable, undecodable, unreadable, or valid JSON
            that isn't an object (a top-level list used to raise
            AttributeError deep in validation and kill startup).
    """
    repeated = []

    def _keep_the_last(pairs: list[tuple[str, object]]) -> dict:
        held = {}
        for key, value in pairs:
            if key in held:
                repeated.append((held, key, held[key]))
            held[key] = value
        return held

    try:
        with open(path, encoding='utf-8') as read_file:
            parsed = json.load(read_file, object_pairs_hook=_keep_the_last)
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as e:
        raise SettingsFileError(f'{path}: not valid JSON ({e})') from e
    except (OSError, UnicodeDecodeError) as e:
        raise SettingsFileError(f'{path}: could not be read ({system_words(e)})') from e
    # Valid JSON the reader cannot hold: an integer past Python's digit
    # limit, or nesting past the recursion limit.
    except (ValueError, RecursionError) as e:
        raise SettingsFileError(f'{path}: could not be parsed ({e})') from e

    if not isinstance(parsed, dict):
        raise SettingsFileError(f'{path}: expected a JSON object, got {type(parsed).__name__}')
    # Named before the key migration below, as the file spells them. A key
    # written twice inside a value that was itself dropped is not named: its
    # whole object is, by the duplicate that dropped it.
    where = _dotted_paths(parsed)
    duplicates = [
        (f'{where[id(held)]}.{key}' if where[id(held)] else key, dropped, held[key])
        for held, key, dropped in repeated
        if id(held) in where
    ]
    # Every reader lands here, which is why the key migration lives here and
    # not in load_settings: the GUI bootstrap, ScopeSession.load_user_settings
    # (which reads the file itself and never calls load_settings), the
    # support-report generator and app_config all go through this function.
    # Running before the caller's validation also means validation never
    # sees, or warns about, the old spellings.
    if migrate_channel_key_names_dict(parsed) and logger is not None:
        logger.info(f'[Settings ] {path}: carried channel keys to their unit-suffixed names')
    if logger is not None:
        logger.debug(f'[Settings ] read {path}')
    return parsed, duplicates


def _dotted_paths(node: object, path: str = '') -> dict[int, str]:
    """The dotted path of every object in ``node``, by its ``id``; a list's items by index."""
    paths = {}
    if isinstance(node, dict):
        paths[id(node)] = path
        children = node.items()
    elif isinstance(node, list):
        children = enumerate(node)
    else:
        return paths
    for key, child in children:
        paths |= _dotted_paths(child, f'{path}.{key}' if path else str(key))
    return paths


def _missing_required_keys(settings: dict) -> list[str]:
    """The keys the app cannot start without that *settings* lacks, sorted."""
    return sorted(_REQUIRED_SETTINGS_KEYS - settings.keys())


def _validate_settings(settings: dict, filepath: str, logger) -> None:
    """Check that loaded settings contain all required keys and types.

    Warns on missing optional keys or type mismatches -- allows the app to
    start with partial config.

    Raises:
        SettingsFileError: the file lacks a key the app cannot start
            without, or holds a block the load's folds cannot read: a
            ``manual_video`` that is not a mapping, a turret slot that is not
            a number, an ``image_mode`` that is not a string beside a retired
            key it is derived from.
    """
    missing = _missing_required_keys(settings)
    if missing:
        raise SettingsFileError(
            f'{filepath}: missing required keys: {missing}. App cannot start without these keys.'
        )
    if 'manual_video' in settings and not isinstance(settings['manual_video'], dict):
        raise SettingsFileError(
            f'{filepath}: "manual_video" should be a dict, '
            f'got {type(settings["manual_video"]).__name__}'
        )
    slots = settings.get('turret_objectives')
    if isinstance(slots, dict):
        for slot in slots:
            try:
                int(slot)
            except ValueError:
                raise SettingsFileError(
                    f'{filepath}: turret slot {slot!r} is not a number'
                ) from None
    retired = 'use_full_pixel_depth' in settings or 'false_color_16bit' in settings
    if retired and 'image_mode' in settings and not isinstance(settings['image_mode'], str):
        raise SettingsFileError(
            f'{filepath}: "image_mode" should be a string, '
            f'got {type(settings["image_mode"]).__name__}'
        )

    # Type checks for critical nested structures
    if 'frame' in settings:
        frame = settings['frame']
        if not isinstance(frame, dict):
            logger.warning(
                f'[Settings ] {filepath}: "frame" should be a dict, got {type(frame).__name__}'
            )
        else:
            for field in ('width', 'height'):
                if field not in frame:
                    logger.warning(f'[Settings ] {filepath}: "frame" missing "{field}"')
                elif not is_integer_number(frame[field]):
                    logger.warning(
                        f'[Settings ] {filepath}: "frame.{field}" should be int, got {type(frame[field]).__name__}'
                    )

    # Validate channel settings have expected structure
    from _lumascope.modules.common_utils import get_channels

    # Presence only: each field's kind and range are the template's and
    # _RANGES', judged where the load repairs the value.
    _REQUIRED_CHANNEL_FIELDS = (
        'illumination_ma',
        'gain_db',
        'exposure_ms',
        'acquire',
        'autofocus',
        'focus_z_um',
    )
    for channel in get_channels():
        if channel not in settings:
            logger.warning(f'[Settings ] {filepath}: missing channel "{channel}"')
            continue
        channel_config = settings[channel]
        if not isinstance(channel_config, dict):
            logger.warning(f'[Settings ] {filepath}: "{channel}" should be dict')
            continue
        for field in _REQUIRED_CHANNEL_FIELDS:
            if field not in channel_config:
                logger.warning(f'[Settings ] {filepath}: "{channel}" missing "{field}"')

    # Validate motion settings
    if 'motion' in settings:
        if not isinstance(settings['motion'], dict):
            logger.warning(f'[Settings ] {filepath}: "motion" should be dict')
        elif 'acceleration_max_pct' not in settings['motion']:
            logger.warning(f'[Settings ] {filepath}: "motion" missing "acceleration_max_pct"')


def _check_container_shape(current, template, path=''):
    """Compare a loaded config against the shipped one, shape only.

    settings.json already describes the structure the rest of the app
    assumes -- 149 places index into these dicts without checking -- so it
    serves as the schema and cannot drift from itself the way a
    hand-maintained one would.

    Only container KIND is compared: a dict where the template has a dict,
    a list where it has a list. Scalars are never inspected, because int
    and float are interchangeable across this file (four per-channel fields
    are declared as either) and null is a legitimate "unset". Rejecting on
    scalar type would throw away configurations that work today, and the
    cost of a false rejection is a user being offered a reset.

    Keys absent from the config are fine -- the default merge fills them,
    and an install predating a migration legitimately lacks whole blocks.
    Keys absent from the TEMPLATE are fine too: users and plugins may hold
    extra ones.

    Returns the mismatches, deepest key path first, each as (the dotted
    path, the kind the template holds, the kind found, the value found).
    """
    problems = []
    for key, template_value in template.items():
        if key not in current:
            continue
        value = current[key]
        where = f'{path}.{key}' if path else key
        for kind in (dict, list):
            if isinstance(template_value, kind) and not isinstance(value, kind):
                problems.append((where, kind.__name__, type(value).__name__, value))
                break
        else:
            if isinstance(template_value, dict):
                problems.extend(_check_container_shape(value, template_value, where))
    return problems


def _deep_merge_defaults(current: dict, defaults: dict, path: str = '', logger=None) -> list[str]:
    """Recursively merge missing keys from defaults into current.

    Only adds keys that are absent in current -- never overwrites existing
    values. Returns list of keys that were added (for logging).
    """
    added = []
    for key, default_value in defaults.items():
        full_key = f'{path}.{key}' if path else key
        if key not in current:
            current[key] = default_value
            added.append(full_key)
        elif isinstance(default_value, dict) and isinstance(current[key], dict):
            added.extend(_deep_merge_defaults(current[key], default_value, full_key, logger))
    return added


def migrate_video_settings_dict(settings_dict: dict) -> bool:
    """Carry a configured manual_video section to its new name, video.

    The rate/duration authority applies to every recording path, not just
    manual record, so the section renamed. Must run on a loaded dict
    before the settings.json default-merge: the merge only ADDS missing
    keys, so without this fold an install carrying manual_video.max_fps
    = 10 would get the shipped video.max_fps = 0 merged in and silently
    lose its configured cap.

    Returns:
        True when a manual_video section was found and folded.
    """
    old = settings_dict.pop('manual_video', None)
    if old is None:
        return False
    video = settings_dict.setdefault('video', {})
    for key, value in old.items():
        video.setdefault(key, value)
    return True


def migrate_block_key_names_dict(settings_dict: dict) -> bool:
    """Carry each block's renamed settings to their new paths: the rows of ``_RENAMED_PATHS`` not under a channel.

    Must run after `migrate_video_settings_dict`, so a key folded from
    manual_video is renamed with the rest; before every repair and
    retirement, which are spelled in the new paths; and before the
    settings.json default-merge, which would otherwise merge the shipped
    value in beside the stored one under the old name (max_duration_s =
    300 beside a stored max_duration_seconds, period_minutes = 20 beside a
    stored period).

    Returns:
        True when at least one key was moved.
    """
    return _move_renamed_paths(settings_dict, channels=False)


# A setting a release retired, as its dotted path: nothing reads it, so a
# stored copy is removed at load whatever it holds. ``*`` is any channel.
# Retiring a setting is a row here.
_RETIRED_PATHS = (
    # Protocol accordions are permanently enabled; a stored preference for
    # the retired toggle would be read by nothing.
    'disable_protocol_accordions',
    # Reusing brightfield's autofocus result for the fluorescence steps was
    # removed, never shown: it skipped their autofocus without moving to
    # that focus, and carried one well's result to the next.
    'protocol.bf_af_for_fluorescence',
    # The longest an auto-gain step waited to converge, unread since its
    # settle became a frame count: the camera's auto-gain refuses a key it
    # does not take, so a stored one would refuse every arm.
    'auto_gain.max_duration_seconds',
    # One brightness target for every kind of light, the shipped 0.3 that no
    # control set: a sparse fluorescence field reaches that mean only with
    # its bright objects clipped. Each kind's target is
    # ``auto_gain.target_fraction``'s now, and a stored one is not carried
    # into it.
    'auto_gain.target_brightness',
    # Seven shipped settings that nothing read: stimulation profiling, whose
    # producer is gone, and the autofocus and stage blocks, which named
    # features not built. A stored copy was readable, unwritable and never
    # range-checked, so it goes with the template's.
    'profiling.stim_profiling',
    'autofocus',
    'stage',
    # The handle trace's object-type sampler was removed: its gc.get_objects()
    # handed the grab and save threads' half-built tuples to another thread,
    # whose tuple() then raised. Its interval has nothing left to set.
    'profiling.handle_trace_obj_sample_every',
    # Two more tracemalloc profilers' switches, retired with them: the memory
    # profiler is the one, and a second start of tracemalloc is ignored.
    'tracemalloc_enabled',
    'profiling.enabled',
    # The cProfile switch, retired the same way: it profiled the one thread
    # that started it, and profile_session samples every thread.
    'cprofile_enabled',
    # The REST server's host, key and CORS origins, which nothing ever read;
    # where it serves is ``address``.
    'rest_api.host',
    'rest_api.api_key',
    'rest_api.cors_origins',
    # The slot a person last turned the turret to, once preferred when two
    # slots carry one objective. Each protocol step now records its own
    # slot, and nothing reads this one.
    'turret_position',
    # The camera driver once chosen in the settings, which nothing read:
    # bring-up asks the camera registry, and a host that wants one driver
    # names it to Lumascope itself.
    'camera_type',
    # A top-level binning factor that nothing writes and no shipped template
    # carries. It was read as the headless binning and always answered 1;
    # binning lives at settings['binning']['size'] as the selector's label.
    # Dropping it means a file that somehow carries one cannot be mistaken
    # for a second, disagreeing source of the same fact.
    'binning_size',
    # A second channel order, once derived from the catalogue for new
    # protocols' steps. Every build follows the drawers' order now, so a
    # stored copy would be an order nothing reads.
    'step_channel_order',
    # A filename prefix every channel once shipped, which nothing reads:
    # a capture's name is built by the writer that saves it.
    '*.file_root',
    # A channel's recording and stimulation dicts, flattened into its block
    # (``_RENAMED_PATHS``): what is left of one is read by nothing, among it
    # the recording rate every protocol video step once copied, where a
    # recording's only limit is ``video.max_fps``.
    '*.video_config',
    '*.stim_config',
    # Whether a recording was saved as frames, a yes or no that left a
    # third format nowhere to go and let the Sequenced format decide whether
    # a recording was stacked: ``video_recording_format`` is the choice.
    'video_as_frames',
    # The switch for an FX2 LED byte trace kept for a question since
    # answered: the I2C write logs every byte the board is sent.
    'fx2_debug_wire_enabled',
    # Luminescence's auto-gain target and exposure ceiling: a luminescence
    # channel offers no auto-gain, so nothing arms with them. The ceiling's
    # 1000 ms was past what a daA3840 1.1's auto-exposure takes.
    'auto_gain.target_fraction.luminescence',
    'auto_gain.max_exposure_ms.luminescence',
)


def _remove_retired_paths(settings_dict: dict, channels: list[str]) -> bool:
    """Remove every ``_RETIRED_PATHS`` setting ``settings_dict`` holds, whatever its value.

    ``channels`` are the keys ``*`` stands for.

    Returns:
        True when at least one was removed.
    """
    removed = False
    for path in _RETIRED_PATHS:
        first, *rest = path.split('.')
        for top in channels if first == '*' else (first,):
            *parents, leaf = (top, *rest)
            holder = settings_dict
            for segment in parents:
                holder = holder.get(segment) if isinstance(holder, dict) else None
            if isinstance(holder, dict) and leaf in holder:
                del holder[leaf]
                removed = True
    return removed


def normalize_loaded_settings(settings_dict: dict) -> bool:
    """Repair loaded values the running version cannot use as written.

    Distinct from the default merge, which only ADDS absent keys. These
    keys are PRESENT and hold something the app would misread: a retired
    spinner label, a format named for a reader. The merge cannot see any
    of them, because nothing is missing. A value outside a setting's range
    is not repaired here: the writer's own rule replaces it after the merge
    and reports it (``settings_paths.replace_refused_stored_values``).

    Returns:
        True when at least one value was repaired.
    """
    # Deferred to break an import cycle: lvp_logger imports load_debug_setting
    # from this module at its module top (before _lumascope.lvp_logger.logger is defined),
    # and both of these import _lumascope.lvp_logger.logger at their own top.
    from _lumascope.modules import image_mode
    from _lumascope.modules.common_utils import get_channels
    from _lumascope.modules.zstack_config import ZStackReference

    changed = _remove_retired_paths(settings_dict, get_channels())

    output_format = settings_dict.get('image_output_format')
    if isinstance(output_format, dict) and output_format.get('run') == 'ImageJ Hyperstack':
        # The file written never changed -- it was always OME-TIFF. Only the
        # label did, because it named a reader instead of the format.
        output_format['run'] = image_mode.OutputFormat.HYPERSTACK.value
        changed = True

    # The z-stack's reference was stored as the spinner's label. It is stored
    # as its ZStackReference value now, and the label is the GUI's own, which
    # may change; these are the labels earlier releases wrote, which do not.
    zstack = settings_dict.get('zstack')
    stored_label = zstack.get('position') if isinstance(zstack, dict) else None
    retired_labels = {
        'Current Position at Top': ZStackReference.TOP,
        'Current Position at Center': ZStackReference.CENTER,
        'Current Position at Bottom': ZStackReference.BOTTOM,
    }
    if isinstance(stored_label, str) and stored_label in retired_labels:
        zstack['position'] = retired_labels[stored_label]
        changed = True

    # Unconfirmed, as stored before the confirmation recorded its topology.
    if settings_dict.get('objective_confirmed') is False:
        settings_dict['objective_confirmed'] = None
        changed = True

    # A turretless confirmation stored before it named the objective it
    # vouched for: that is the objective stored beside it. Converted here,
    # before a refused stored id is replaced, so a replacement leaves the
    # confirmation naming the id a person picked and the objective unknown.
    if settings_dict.get('objective_confirmed') == 'turretless':
        settings_dict['objective_confirmed'] = settings_dict.get('objective_id')
        changed = True

    # A plate the catalogue has renamed since this file named it, folded to
    # the key so the one store every reader trusts never carries a spelling
    # the catalogue lacks. Whether the plate exists at all is answered where
    # it is selected, against the catalogue -- not here, where refusing
    # would mean discarding the whole file.
    protocol_settings = settings_dict.get('protocol')
    if isinstance(protocol_settings, dict):
        stored_plate = protocol_settings.get('labware')
        folded_plate = labware_loader.canonical_plate_name(stored_plate)
        if folded_plate != stored_plate:
            protocol_settings['labware'] = folded_plate
            changed = True

    return changed


# The focus every channel shipped with before the template stopped carrying
# one. It was merged into each current.json for every channel nobody saved, so
# a stored focus of exactly this value is a channel whose focus was never set.
# Every writer stores a measured stage Z, which does not land on it.
_RETIRED_SHIPPED_FOCUS_UM = 4950.0


def forget_shipped_focus(settings_dict: dict) -> list[str]:
    """Read a channel focus still holding the old shipped value as never saved.

    A channel with no saved focus takes the stage's current Z wherever a step
    is built for it; the shipped number made every unsaved channel look saved,
    so its steps went to that height instead.

    Returns:
        The channels whose focus was set to None, in channel order.
    """
    from _lumascope.modules.common_utils import get_channels

    forgotten = []
    for channel in get_channels():
        channel_config = settings_dict.get(channel)
        if (
            isinstance(channel_config, dict)
            and channel_config.get('focus_z_um') == _RETIRED_SHIPPED_FOCUS_UM
        ):
            channel_config['focus_z_um'] = None
            forgotten.append(channel)
    return forgotten


# The reserved top-level keys a preparation leaves in the dict it prepared,
# each a fact of that load for the session the dict is handed to. The
# session's factory takes them out before the dict is any session's store
# (the ``take_`` functions below), so they never reach a file; the shape and
# range checks walk the template, which has no such key. Held in the dict,
# never in this module: a load whose dict no session takes (a test's, a
# window closed before its bring-up) tells no other session what it found.
#
# Each old channel name the stock rename moved, and the stock key it moved
# to -- names only.
OLD_CHANNEL_BLOCKS = '_old_channel_blocks'
# The stored values the load replaced, as ``(path, saved, used)``, not yet
# told: the preparation runs before any host has a listener to show them to,
# so the session tells them once it has one.
STORED_REPLACEMENTS = '_stored_replacements'
# The user's settings file the load set aside, as ``(path, reason)``: the
# dict is the shipped template, and its session is provisional.
SET_ASIDE = '_settings_set_aside'


def _tell_replaced(settings_dict: dict, replacements: list[tuple[str, object, object]]) -> None:
    """Record ``replacements`` in ``settings_dict``, for its session to tell."""
    settings_dict.setdefault(STORED_REPLACEMENTS, []).extend(replacements)


def take_stored_replacements(settings_dict: dict) -> list[tuple[str, object, object]]:
    """The stored values the load of ``settings_dict`` replaced, taken out of it;
    empty when it replaced none."""
    return settings_dict.pop(STORED_REPLACEMENTS, [])


def take_set_aside(settings_dict: dict) -> tuple[str, str] | None:
    """The user's settings file the load of ``settings_dict`` set aside, as
    ``(path, reason)``, taken out of it; None when the load used it."""
    return settings_dict.pop(SET_ASIDE, None)


def take_old_channel_blocks(settings_dict: dict) -> dict[str, str]:
    """The old channel names the stock rename moved, each with its stock key,
    taken out of the prepared ``settings_dict``; empty when it moved none."""
    return settings_dict.pop(OLD_CHANNEL_BLOCKS, {})


def fold_old_channel_blocks(logger: logging.Logger, settings_dict: dict) -> None:
    """Rename each old channel block to its stock key, before any reader of a block.

    A file an earlier release wrote keys its fluorescence blocks by the old
    color names. Every reader before the scope exists -- the validation,
    the focus retirement, the repairs, the merge, the range check -- reads
    the release's keys, so each old block becomes its stock key's here
    (``channel_record.release_old_names``) and is read there; the unit is not
    known yet, and its bring-up places them by its own LEDs
    (``ScopeSession._place_old_channel_blocks``), from the record this
    leaves under ``OLD_CHANNEL_BLOCKS``. Run again on its own result it
    changes nothing, and keeps the record.

    An old block whose stock key already holds one (a file written across a
    rollback, or by hand) is dropped, the stock key's kept, and the drop is
    told with the load's replacements: the release has no setting of that
    name.
    """
    from _lumascope.modules.channel_record import release_old_names

    moved = {}
    dropped = []
    for old in release_old_names():
        if old.name not in settings_dict:
            continue
        block = settings_dict.pop(old.name)
        if old.stock_key in settings_dict:
            dropped.append((old.name, block, None))
            continue
        settings_dict[old.stock_key] = block
        moved[old.name] = old.stock_key
    if moved:
        settings_dict.setdefault(OLD_CHANNEL_BLOCKS, {}).update(moved)
        logger.info(
            '[Settings ] Renamed the old channel settings to their stock keys: '
            + ', '.join(f'{old} -> {stock}' for old, stock in moved.items())
        )
    if dropped:
        _tell_replaced(settings_dict, dropped)


def _apply_load_migrations(logger, settings_dict: dict) -> None:
    """Every fold that must run on a loaded dict before the default merge.

    Order matters against the merge, not among themselves: the merge only
    ADDS missing keys, so a rename left unfolded here would get the shipped
    default merged in beside the user's value and the real one would sit
    unread.
    """
    from _lumascope.modules import image_mode

    fold_old_channel_blocks(logger, settings_dict)
    if image_mode.migrate_settings_dict(settings_dict):
        logger.info('[Settings ] Consolidated capture/save toggles into image_mode')
    if migrate_video_settings_dict(settings_dict):
        logger.info('[Settings ] Renamed manual_video settings section to video')
    if migrate_block_key_names_dict(settings_dict):
        logger.info('[Settings ] Renamed stored keys to their unit-suffixed names')
    if normalize_loaded_settings(settings_dict):
        logger.info('[Settings ] Repaired stored values the running version cannot use')


def _retire_shipped_values(logger, settings_dict: dict) -> None:
    """Every stored value that is read as never set, on a FILE only.

    A retirement reads a value the template once shipped as the absence of
    a choice. It is the file's, never a handed dict's: a caller who hands
    that value asked for it.
    """
    forgotten = forget_shipped_focus(settings_dict)
    if forgotten:
        logger.info(
            f'[Settings ] No focus was ever saved for {", ".join(forgotten)}: '
            'their steps take the current Z'
        )


def _load_and_validate(logger, filepath: str) -> dict:
    """Read one settings file and check it carries the keys the app needs.

    Its old channel blocks are renamed first, so the check, and every
    reader after it, sees them under the release's keys.
    """
    loaded, duplicates = read_settings_json(filepath, logger)
    if duplicates:
        _tell_replaced(loaded, duplicates)
    fold_old_channel_blocks(logger, loaded)
    _validate_settings(loaded, filepath, logger)
    return loaded


def load_template(logger: logging.Logger, template_path: str) -> dict:
    """The shipped template, a block for every catalog key, checked for the keys the app needs.

    Read as a file the installation ships, not as the user's: a template
    that is missing, will not parse, or cannot give every catalog key a
    block is the installation's fault and raises ``InstallationFileError``,
    never a reason to skip the step that needed it.
    """
    template = read_installation_file(template_path)
    missing = _missing_required_keys(template)
    if missing:
        raise InstallationFileError(template_path, f'lacks the keys LumaViewPro needs: {missing}')
    _give_every_channel_a_block(template, template_path)
    _validate_settings(template, template_path, logger)
    return template


def _give_every_channel_a_block(template: dict, template_path: str) -> None:
    """Every catalog key's block: its own, else a copy of its modality's default.

    The file names a block only for a key with values of its own; every
    other key takes ``channel_defaults``' block for its modality, so a key
    added to the catalog has settings without an edit here. The defaults
    are consumed: no prepared dict, published template or saved file holds
    them, so the only blocks a caller sees are channels.

    Raises:
        InstallationFileError: ``channel_defaults`` is missing or is not a
            mapping of blocks, or has no block for the modality of a key
            the file names none for.
    """
    # Deferred: channel_record imports lvp_logger, which imports this module.
    from _lumascope.modules.channel_record import release_channels

    defaults = template.pop('channel_defaults', None)
    if not isinstance(defaults, dict) or not all(isinstance(b, dict) for b in defaults.values()):
        raise InstallationFileError(
            template_path, f'has no usable channel_defaults (found {defaults!r})'
        )
    unfilled = []
    for record in release_channels():
        if record.key in template:
            continue
        default = defaults.get(record.modality)
        if default is None:
            unfilled.append(f'{record.key} ({record.modality})')
            continue
        template[record.key] = copy.deepcopy(default)
    if unfilled:
        raise InstallationFileError(
            template_path, f'has no block and no channel_defaults block for {unfilled}'
        )


def _normalize_turret_slot_keys(settings: dict) -> None:
    """Turret slot keys become ints, because a turret position is a number.

    JSON object keys are strings whether the value is a number or not, so a
    position round-trips through the file as "1" and has to be converted back
    on the way in. Every consumer downstream works in ints -- the motion API
    subscripts the config with a live motor position, and its type hint says
    dict[int, str] -- so this is the single boundary where the storage type
    becomes the runtime type.

    It lives here rather than in the GUI's settings load because a headless or
    REST caller runs this pipeline and never runs that widget: with the
    conversion in the widget the two hosts disagreed about the key type, which
    put duplicate keys in the saved file and raised KeyError off the GUI.
    """
    slots = settings.get('turret_objectives')
    if not isinstance(slots, dict):
        return
    settings['turret_objectives'] = {int(k): v for k, v in slots.items()}


def stored_path(path: str, directory: str) -> str:
    """A path setting as it is stored: a relative path is the data root's, made absolute.

    The one rule for a stored path wherever it enters -- the settings file at
    load, and the setting's writer after. The shipped template holds
    relative paths (``live_folder``, ``protocol.filepath``), which mean the
    installation's; left relative, each reader would open them against the
    process's working folder, which is whatever folder it was started in.
    ``directory`` is the data root. Links are not followed, as the data
    root's own answer does not follow them: a folder of links into a
    checkout keeps its own data.
    """
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(directory, path))


def bring_up_live_folder(live_folder: str, directory: str) -> tuple[str, OSError | None]:
    """The live folder as it is stored: absolute (``stored_path``), and created.

    The one rule for the value wherever it enters -- the settings file at
    load, and ``ScopeSession.set_live_folder`` after. An installed build's
    working folder is not writable, so a folder left relative to it could
    not be created.

    Returns:
        The folder as it is stored, and the error that kept it from being
        created, or None. What a folder that cannot be created means is the
        entry's: at load it stays the person's, at a write it is refused.

    Raises:
        ValueError: ``live_folder`` is a string no file system can name (a
            NUL byte).
    """
    live_folder = stored_path(live_folder, directory)
    try:
        pathlib.Path(live_folder).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return live_folder, e
    return live_folder, None


def prepare_settings(
    logger: logging.Logger, directory: str, *, fall_back_to_template: bool
) -> dict:
    """Read the settings file and make it USABLE. Every host runs this.

    Reading the file is only the first step. A settings dict is not usable
    until its shape has been checked against the shipped template, its
    retired spellings folded forward, its unusable values repaired, and
    the keys added by newer releases merged in. A host that runs only the
    read gets a dict that parses and is silently missing everything the
    running version added since the file was written.

    ``fall_back_to_template`` answers the one question with no
    host-independent answer: what to do when current.json exists and
    cannot be used. The GUI comes up on the shipped defaults and asks the
    user. A headless caller has nobody to ask, and handing it a plausible
    configuration that is not the user's is worse than refusing, so it
    gets the exception.

    Returns:
        The prepared settings. When the user's file was set aside they are
        the template's, and carry ``(path, reason)`` under ``SET_ASIDE``.
    """
    current_path = current_json_path(directory)
    template_path = template_path_for(directory)
    data_dir = os.path.dirname(current_path)

    if os.path.exists(current_path):
        # Read first, outside the except below: a template that will not
        # parse is the installation's fault (``InstallationFileError``) and
        # is never reported as "current.json could not be used", which
        # would send the user to delete the one file that was still good.
        template = load_template(logger, template_path)
        try:
            prepared = _load_and_validate(logger, current_path)
            _retire_shipped_values(logger, prepared)
            prepared = prepare_loaded(
                logger, prepared, template, directory, source=current_path, handed=False
            )
        except (json.JSONDecodeError, ValueError) as e:
            # What the unusable file's read replaced goes with its dict:
            # nothing in a file the app does not run on is this load's to tell.
            if not fall_back_to_template:
                raise
            # current.json is unusable. Come up on the shipped template so the
            # user gets a working app and a chance to decide -- but do NOT
            # touch their file. It is the only copy of their configuration,
            # and the running app is now holding template values that would
            # overwrite it on the next save.
            logger.error(
                f'[Settings ] {current_path} could not be used ({e}); '
                'starting from the shipped defaults. The file has NOT been '
                'modified and no settings will be saved until this is resolved.'
            )
            prepared = prepare_loaded(
                logger,
                copy.deepcopy(template),
                template,
                directory,
                source=template_path,
                handed=False,
            )
            prepared[SET_ASIDE] = (current_path, str(e))
        return prepared

    if os.path.exists(template_path):
        template = load_template(logger, template_path)
        prepared = prepare_loaded(
            logger,
            copy.deepcopy(template),
            template,
            directory,
            source=template_path,
            handed=False,
        )
        return prepared

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Couldn't find 'data' directory at {data_dir}")
    raise FileNotFoundError(f'No settings files found in {data_dir}')


def _drop_controls_not_offered(
    settings_dict: dict, template: dict, *, source: str, handed: bool
) -> list[tuple[str, object, object]]:
    """Remove each channel field ``settings_dict`` stores that its channel's template block lacks.

    The template's channel blocks are the one statement of the controls a
    channel offers (no auto-gain on luminescence, no Sum, False Color or
    stimulation on transmitted light), and a write refuses a field its
    channel's block does not carry. An earlier release stored every control
    on every channel, so a file can still hold one; removed here, the
    stored block carries what the template's does, and "carried" has one
    answer. A key that is not a channel field is left: users and plugins
    may hold extra ones.

    Returns:
        ``(path, saved, None)`` for each removed control that was on, a
        value other than its off one (``channel_record.CONTROL_OFF``: False, or a
        Sum of 1): what the channel did changes, so it is told; one that was
        off goes silently, since nothing does, and so does a removed value
        that is no control (a stimulation pulse's width).

    Raises:
        SettingRefusedError: ``'not_offered'``, ``handed`` and the dict
            carries such a field: a handed dict is a write of every key,
            refused as a write of it is. Nothing is removed.
    """
    # Imported here: protocol's own imports reach this module.
    import dataclasses

    from _lumascope.modules.common_utils import get_channels
    from _lumascope.modules.exceptions import SettingRefusedError
    from _lumascope.modules.channel_record import CONTROL_OFF
    from _lumascope.modules.protocol import ChannelSettings

    fields = {field.name for field in dataclasses.fields(ChannelSettings)}
    uncarried = [
        (channel, field)
        for channel in get_channels()
        if isinstance(settings_dict.get(channel), dict) and isinstance(template.get(channel), dict)
        for field in (settings_dict[channel].keys() & fields) - template[channel].keys()
    ]
    if handed and uncarried:
        channel, field = uncarried[0]
        raise SettingRefusedError(
            'not_offered',
            f'{channel}.{field}',
            'the channel does not carry it',
            subject=f"{source}'s {channel}.{field}",
        )
    told = []
    for channel, field in sorted(uncarried):
        saved = settings_dict[channel].pop(field)
        if field in CONTROL_OFF and saved != CONTROL_OFF[field]:
            told.append((f'{channel}.{field}', saved, None))
    return told


def prepare_loaded(
    logger: logging.Logger,
    loaded: dict,
    template: dict,
    directory: str,
    *,
    source: str,
    handed: bool,
) -> dict:
    """The one preparation every settings dict gets: ``loaded`` made USABLE against ``template``.

    Reading a file, or taking a dict from a caller's hand, is only the
    first step. In order: the containers are held to the template's kinds
    (the merge would not repair a mismatch, it only recurses where both
    sides are dicts, so this comes first); the retired spellings and the
    values the running version cannot use are folded forward; a numpy
    scalar or a closed set's member, a caller's or a fold's, at any depth,
    is made the plain value it holds, so the store and the file written
    from it hold plain data; the turret
    slot keys become ints on BOTH sides before the merge, because merged
    afterwards the template's string keys would sit beside the stored int
    keys and the normalization that followed would let the template's
    ``None`` win over every stored assignment; the keys newer releases
    added are merged in; a stored derived value is made the release's
    derivation; a channel field its channel's template block does not
    carry, a control the channel does not offer, is removed
    (``_drop_controls_not_offered``); the values are held to the writer's ranges; the
    live folder is brought up, and the stored relative paths made the data
    root's (``stored_path``). Run again on its own result it changes
    nothing, so a dict the file's preparation already made usable goes
    through a session's door unchanged.

    ``source`` is what a refusal names: the file's path, or the name of
    the argument a caller handed the dict as. ``handed`` is where the
    ranges row's two contracts part: a stored value the writer refuses is
    replaced by the shipped one and queued to be told once, since nobody
    can fix a file at load; a handed value is a write of every key at once
    and is refused as a write is. A container of the wrong kind is the
    file's ``SettingsFileError``, naming the file, or the argument's
    ``ArgumentRefusedError('wrong_kind')``, naming the key. ``handed`` is
    also ``ScopeSession.create``'s door, its one caller that passes True,
    and every host's dict passes it, so a live folder that cannot be
    created is warned about there alone: the drive, not the dict, holds
    that condition, so a second preparation would say it again.

    ``template`` is ``load_template``'s answer, never read a second way;
    it is copied here, so the merge never aliases its blocks into the
    store.

    Returns:
        ``loaded``, prepared in place.

    Raises:
        SettingsFileError: a file whose containers are not the template's
            kinds.
        ArgumentRefusedError: ``'wrong_kind'``, a handed dict's container
            that is not the template's kind; ``argument`` is its dotted
            path under ``source``.
        SettingRefusedError: a handed dict's value the writer refuses, with
            the write's own reason (``'out_of_range'``, ``'wrong_kind'``,
            ``'not_a_number'``); ``'not_offered'``, a handed dict's channel
            field its channel does not carry.
        ArgumentRefusedError: ``'gain_range_inverted'``, a handed dict's
            auto-gain range whose minimum gain is above its maximum.
    """
    template = copy.deepcopy(template)
    _normalize_turret_slot_keys(template)
    problems = _check_container_shape(loaded, template)
    if problems:
        if handed:
            where, want, _got, value = problems[0]
            raise ArgumentRefusedError(
                'wrong_kind', argument=f'{source}.{where}', value=value, takes=f'a {want}'
            )
        raise SettingsFileError(
            f'{source}: structure does not match settings.json -- '
            + '; '.join(f'{where}: expected {want}, got {got}' for where, want, got, _ in problems)
        )
    _apply_load_migrations(logger, loaded)
    # After the migrations, so a value one writes (a migrated image mode) is
    # plain data too, as a value a caller handed is.
    python_values(loaded)
    _normalize_turret_slot_keys(loaded)
    added = _deep_merge_defaults(loaded, template, logger=logger)
    if added:
        logger.info(f'[Settings ] Merged {len(added)} missing keys from settings.json: {added}')
    # Imported here: settings_paths' own imports reach this module (lvp_logger).
    from _lumascope.modules.settings_paths import (
        refuse_handed_values,
        replace_refused_stored_values,
        store_counts_as_integers,
    )

    dropped = _drop_controls_not_offered(loaded, template, source=source, handed=handed)
    if handed:
        refuse_handed_values(loaded, template)
    else:
        replaced = replace_refused_stored_values(loaded, template)
        told = dropped + (replaced.replacements if replaced is not None else [])
        if told:
            _tell_replaced(loaded, told)
    store_counts_as_integers(loaded, template)
    # A folder that cannot be created stays the person's: replacing it would
    # send their captures somewhere they will not look and save the
    # replacement over their choice. Captures into it are refused by the
    # capture-location owner, naming it, until it is reachable.
    loaded['live_folder'], unreachable = bring_up_live_folder(loaded['live_folder'], directory)
    # An empty or null path is no path: no protocol to open, the trace's
    # default folder.
    if loaded['protocol']['filepath']:
        loaded['protocol']['filepath'] = stored_path(loaded['protocol']['filepath'], directory)
    if loaded['profile_trace_output_dir']:
        loaded['profile_trace_output_dir'] = stored_path(
            loaded['profile_trace_output_dir'], directory
        )
    if unreachable is not None and handed:
        logger.warning(
            f'[Settings ] The live folder {loaded["live_folder"]} could not be created '
            f'({unreachable}); captures into it are refused until it is reachable.'
        )
    return loaded


def load_lvp_settings(logger: logging.Logger, lvp_appdata: str) -> dict:
    """Prepare the app's settings, on the shipped template if current.json is unusable.

    The preparation itself is prepare_settings, which every host shares.
    What is specific to the app is the fallback and its verdict: a
    current.json it cannot use is answered with the template, carrying
    ``SET_ASIDE``, which makes the session it is handed to provisional.

    Returns:
        The prepared settings: the dict the app hands to
        ``ScopeSession.create``, which takes its own copy.
    """
    return prepare_settings(logger, lvp_appdata, fall_back_to_template=True)


def fall_back_to_template(logger: logging.Logger, lvp_appdata: str, reason: str) -> dict:
    """The shipped template, prepared, after a LATE rejection of current.json.

    ``prepare_settings`` already runs this recovery for a current.json that
    will not parse or whose containers are the wrong kind. A value that
    parses, has the right container shape, and is STILL not usable -- a
    binning label naming no factor the arithmetic accepts -- cannot be
    caught there: it is only discovered later, when something tries to
    configure a scope from it. Same policy, later trigger.

    The caller composes its session from the dict returned; the session
    takes its own copy, so nothing else holds the rejected values.

    The dict carries ``(path, reason)`` under ``SET_ASIDE``, the half that
    keeps the promise: the session it is handed to is provisional, so it
    saves nothing and says so, instead of writing template values over the
    only copy of the user's configuration. The file itself is not touched.

    Returns:
        The shipped template, prepared as a stored file is, carrying
        ``SET_ASIDE``.
    """
    current_path = current_json_path(lvp_appdata)
    template_path = template_path_for(lvp_appdata)
    template = load_template(logger, template_path)

    logger.error(
        f'[Settings ] {current_path} could not be used ({reason}); '
        'starting from the shipped defaults. The file has NOT been '
        'modified and no settings will be saved until this is resolved.'
    )
    prepared = prepare_loaded(
        logger, copy.deepcopy(template), template, lvp_appdata, source=template_path, handed=False
    )
    prepared[SET_ASIDE] = (current_path, reason)
    return prepared


def retire_rejected_current_json(path: str) -> pathlib.Path:
    """Move the unusable current.json at ``path`` aside so a fresh one can take its place.

    Renamed, never deleted: it is the user's only copy of their
    configuration, and support can often read what they had out of it even
    when the app could not. Returns the new path.

    Called only after a human has chosen to start over -- the rename is the
    point of no return for that file's role, and nothing should reach it by
    timeout, by a dismissed dialog, or by any other default.

    Raises:
        SettingsFileNotReplacedError: The rename failed. The settings stay
            provisional, so the question can be answered again.
    """
    stamp = time.strftime('%Y%m%d-%H%M%S')
    retired = pathlib.Path(f'{path}.rejected-{stamp}')
    try:
        os.replace(path, retired)
    except OSError as e:
        raise SettingsFileNotReplacedError(path, e) from e
    logging.getLogger('LVP').warning(
        f'[Settings ] settings reset by user choice; previous file kept at {retired}'
    )
    return retired


def current_json_path(directory: str | os.PathLike) -> str:
    """The live user configuration of the installation at ``directory``.

    The one spelling of where it lives, for its reader here and for each
    host that names it to ``ScopeSession.create(settings_file=...)``.
    """
    return os.path.join(directory, 'data', 'current.json')


def template_path_for(directory: str | os.PathLike | None) -> str:
    """The shipped template the installation at ``directory`` is prepared from.

    ``resolve_data_file``'s answer: an installed build's own, never a copy
    an earlier build of the version left in its data folder, whose missing
    keys would never be merged in.
    """
    return str(resolve_data_file('settings.json', installation_path=directory))


def handed_installation_template(installation_path: str | os.PathLike | None) -> str:
    """``template_path_for(installation_path)``, refusing an ``installation_path`` that is no installation.

    The template is what makes a folder an installation: every key a
    session's settings lack is merged from it. A folder the caller names
    without one is the caller's mistake, so it is refused as theirs, not
    told to reinstall. With no ``installation_path`` the folder is the process's
    own, and a template missing there is the installation's
    (``load_template``'s ``InstallationFileError``). Asked of the resolver,
    so an installed build's data folder, whose template is the build's, is
    an installation.

    Raises:
        ArgumentRefusedError: ``'not_an_installation'``, ``installation_path``
            holds no template.
    """
    path = template_path_for(installation_path)
    if installation_path is not None and not os.path.isfile(path):
        raise ArgumentRefusedError(
            'not_an_installation', argument='installation_path', value=installation_path
        )
    return path


# ``lvp_lock_port``'s range: a port, 0 taking an ephemeral one (the test
# fixtures' "hold no fixed port").
LOCK_PORT_TAKES = 'a whole number from 0 to 65535'


def lock_port_taken(port: object) -> bool:
    """``lvp_lock_port``'s one rule: whether ``port`` is a whole number from 0 to 65535.

    Here, not in ``settings_paths``, so the launch judges the port before
    its window without loading what that module loads; its ``_RANGES`` row
    holds a write and a load to it through ``judge_lock_port``.
    """
    return is_integer_number(port) and 0 <= port <= 65535


def judge_lock_port(port: object) -> None:
    """Refuse a port ``lock_port_taken`` does not take: the rule as the writer's table holds it.

    Raises:
        ArgumentRefusedError: ``'wrong_kind'``, not a whole number;
            ``'out_of_range'``, outside 0 to 65535.
    """
    if lock_port_taken(port):
        return
    reason = 'out_of_range' if is_integer_number(port) else 'wrong_kind'
    raise ArgumentRefusedError(reason, argument='lvp_lock_port', value=port, takes=LOCK_PORT_TAKES)


def is_true_or_false(value: object) -> bool:
    """``debug_mode``'s kind, as preparation holds it to the shipped value's: a ``bool``."""
    return isinstance(value, bool)


def read_before_preparation(
    directory: str, key: str, takes: Callable[[object], bool]
) -> tuple[object, str]:
    """One installation-only setting, read before the settings are prepared.

    For what a process needs before ``prepare_settings`` can run: the
    instance lock a second launch must meet before it touches the files,
    and the logger configured before anything logs.
    Read only, by preparation's own rule: ``current.json`` is live, and the
    shipped ``settings.json`` answers when ``current.json`` is missing,
    unusable (preparation reports that once it runs), lacks the key (a
    key a later release added), or holds a value ``takes`` refuses, which
    preparation replaces with the shipped one and tells once
    (``StoredSettingReplacedNotice``). The shipped file is read only then,
    so a launch whose ``current.json`` holds a good value needs none. Every
    other reader indexes the prepared store.

    Args:
        takes: The key's rule, whether the setting takes a value: the
            rule the writer holds it to.

    Returns:
        The value, and the basename of the file it came from.

    Raises:
        InstallationFileError: the shipped ``settings.json`` is missing,
            unusable, or lacks ``key``. The installation is at fault, so
            the caller does not answer with a default: the launch stops and
            names the file.
    """
    # A key written twice is told by the preparation, once.
    try:
        live, _duplicates = read_settings_json(current_json_path(directory))
    except (FileNotFoundError, SettingsFileError):
        live = {}
    if key in live and takes(live[key]):
        return live[key], 'current.json'
    template_path = template_path_for(directory)
    template = read_installation_file(template_path)
    if key not in template:
        raise InstallationFileError(template_path, f'has no {key!r}')
    return template[key], 'settings.json'


def load_debug_setting(directory: str) -> bool:
    global debug_setting, debug_setting_source
    debug_setting, debug_setting_source = read_before_preparation(
        directory, 'debug_mode', is_true_or_false
    )
    return debug_setting
