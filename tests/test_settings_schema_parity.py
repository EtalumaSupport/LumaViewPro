# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Schema parity between data/settings.json and data/current.json.

settings.json holds user defaults + overrides; current.json is the derived
runtime state the app writes back at clean shutdown. The two must carry the
same schema (same top-level keys, same per-layer keys) except for keys that
exist only at runtime -- those are enumerated explicitly below, each with the
reason it is runtime-only.

current.json is gitignored and machine-local, so only the checks against the
committed settings.json run unconditionally. The full two-file parity checks
run where a current.json exists (any machine the app has run on) and skip
elsewhere (fresh clone, CI); they compare only in the direction that is valid
for an on-disk snapshot of any age -- keys the runtime persisted that have no
default and no exemption. The other direction (a settings.json key absent
from current.json) is expected of a stale snapshot: the loader merges new
defaults into current.json in memory, and the file catches up on the next
clean shutdown, so asserting it against the on-disk file would fail spuriously.
"""

import dataclasses
import json
import pathlib

import pytest

from _lumascope.modules import common_utils, settings_init
from _lumascope.modules.channel_record import release_old_names
from _lumascope.modules.protocol import ChannelSettings
from tests.settings_fixtures import shipped_template

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CURRENT_PATH = REPO_ROOT / 'data' / 'current.json'

# Top-level keys that exist ONLY in current.json, on purpose, each with the
# reason it is runtime-only. None now.
RUNTIME_ONLY_TOP_LEVEL: set[str] = set()

# Legacy sections a load-time migration folds away. An on-disk
# current.json of any age may still carry them (the loader retires them
# at the next load, and the file catches up at the next clean shutdown),
# so they are exempt from the current-only check -- but they must never
# reappear in settings.json, where they would resurrect the retired
# schema:
# - manual_video: renamed to video (the rate/duration authority applies
#   to every recording path); folded by migrate_video_settings_dict.
# - the old channel names (the release's OldChannelNames): each block is
#   renamed to its LED's key at preparation and placed by the unit at
#   bring-up.
# - every retired top-level setting (``settings_init._RETIRED_PATHS``, the
#   one list of them): removed at load whatever it holds.
# - every renamed top-level setting's old name (``settings_init._RENAMED_PATHS``):
#   moved at load to its new path.
MIGRATED_TOP_LEVEL = {
    'manual_video',
    *(old.name for old in release_old_names()),
    *(path for path in settings_init._RETIRED_PATHS if '.' not in path),
    *(old for old, _new in settings_init._RENAMED_PATHS if '.' not in old),
}

# Per-layer (nested dict) keys that exist ONLY in current.json, on purpose,
# keyed by the top-level entry they live under. None now: the frame's
# unbinned region (frame.native_width / frame.native_height), the last one,
# is shipped in settings.json, since the saved frame always carries it and
# settings preparation adds it to an older current.json.
RUNTIME_ONLY_PER_LAYER: dict[str, set[str]] = {}

# Per-layer keys a load renames or drops, exempt on EVERY layer rather
# than under one named entry the way RUNTIME_ONLY_PER_LAYER works -- all seven
# layers carry them. A current.json of any age may still hold the old
# spellings until its next clean shutdown; migrate_channel_key_names_dict moves
# them at load, and normalize_loaded_settings drops the retired ones. Like
# MIGRATED_TOP_LEVEL they must never come back in settings.json, where they
# would resurrect the retired schema:
# - every renamed key of every layer (a ``*.<key>`` row of
#   ``settings_init._RENAMED_PATHS``), each a ChannelSettings field's name now.
# - every retired key of every layer (a ``*.<key>`` row of
#   ``settings_init._RETIRED_PATHS``).
MIGRATED_PER_LAYER = {
    *(
        old.removeprefix('*.')
        for old, _new in settings_init._RENAMED_PATHS
        if old.startswith('*.') and old.count('.') == 1
    ),
    *(
        path.removeprefix('*.')
        for path in settings_init._RETIRED_PATHS
        if path.startswith('*.') and path.count('.') == 1
    ),
}

# Nested keys a load drops, keyed by the dotted path of the entry they
# lived under: every dotted ``settings_init._RETIRED_PATHS`` row below a named
# entry. A current.json of any age may still hold them until its next clean
# shutdown; they must never come back in settings.json.
RETIRED_PER_LAYER: dict[str, set[str]] = {}
for _path in settings_init._RETIRED_PATHS:
    _parent, _, _leaf = _path.rpartition('.')
    if _parent and '*' not in _parent:
        RETIRED_PER_LAYER.setdefault(_parent, set()).add(_leaf)
# And every channel field a channel's template block does not carry, a
# control the channel does not offer, which the load drops
# (``settings_init._drop_controls_not_offered``): an earlier release stored
# every control on every channel.
for _channel, _block in shipped_template().items():
    if _channel in common_utils.get_channels():
        RETIRED_PER_LAYER.setdefault(_channel, set()).update(
            {field.name for field in dataclasses.fields(ChannelSettings)} - _block.keys()
        )

# Nested keys a load renames, under the same terms: every old path of
# ``settings_init._RENAMED_PATHS`` below a named entry, keyed by that entry.
RENAMED_PER_LAYER: dict[str, set[str]] = {}
for _old, _new in settings_init._RENAMED_PATHS:
    _parent, _, _leaf = _old.rpartition('.')
    if _parent and '*' not in _parent:
        RENAMED_PER_LAYER.setdefault(_parent, set()).add(_leaf)


requires_current_json = pytest.mark.skipif(
    not CURRENT_PATH.exists(),
    reason='data/current.json is runtime-written and gitignored; parity '
    'against it can only run on a machine the app has run on',
)


def _load_settings():
    # The template as every host reads it: a block for every catalogue key.
    return shipped_template()


def _load_current():
    return json.loads(CURRENT_PATH.read_text())


def _entry_at(settings: dict, dotted: str) -> dict:
    """The nested entry at ``dotted``, or an empty dict where there is none."""
    entry = settings
    for part in dotted.split('.'):
        entry = entry.get(part) if isinstance(entry, dict) else None
    return entry if isinstance(entry, dict) else {}


def test_settings_defaults_carry_no_runtime_only_keys():
    """The committed defaults file must stay free of runtime state.

    Deterministic (reads only the committed settings.json). If a key on the
    runtime-only lists gains a default in settings.json, the exemption is no
    longer honest -- either the key stopped being runtime-only (retire the
    exemption) or runtime state leaked into the defaults file (remove the key).
    """
    settings = _load_settings()
    resurrected_layer = sorted(
        f'{key}.{sub}'
        for key, value in settings.items()
        if isinstance(value, dict)
        for sub in MIGRATED_PER_LAYER & set(value)
    )
    assert not resurrected_layer, (
        f'migrated-away per-layer keys reappeared in settings.json: '
        f'{resurrected_layer} -- the load-time migration retired these; '
        'shipping a default would resurrect the retired schema'
    )
    leaked_top = RUNTIME_ONLY_TOP_LEVEL & set(settings)
    assert not leaked_top, (
        f'runtime-only keys leaked into settings.json: {sorted(leaked_top)} -- '
        'remove them from the defaults file or retire their '
        'RUNTIME_ONLY_TOP_LEVEL exemption'
    )
    resurrected = MIGRATED_TOP_LEVEL & set(settings)
    assert not resurrected, (
        f'migrated-away sections reappeared in settings.json: {sorted(resurrected)} -- '
        'the load-time migration retired these; shipping a default would '
        'resurrect the retired schema'
    )
    leaked_layer = [
        f'{key}.{sub}'
        for key, subkeys in RUNTIME_ONLY_PER_LAYER.items()
        if isinstance(settings.get(key), dict)
        for sub in subkeys
        if sub in settings[key]
    ]
    assert not leaked_layer, (
        f'runtime-only per-layer keys leaked into settings.json: {leaked_layer} -- '
        'remove them from the defaults file or retire their '
        'RUNTIME_ONLY_PER_LAYER exemption'
    )
    retired_back = [
        f'{key}.{sub}'
        for table in (RETIRED_PER_LAYER, RENAMED_PER_LAYER)
        for key, subkeys in table.items()
        for sub in subkeys & set(_entry_at(settings, key))
    ]
    assert not retired_back, (
        f'retired per-layer keys reappeared in settings.json: {retired_back} -- '
        'the loader drops these; shipping a default would resurrect them'
    )


@requires_current_json
def test_top_level_key_parity():
    settings, current = _load_settings(), _load_current()
    current_only = set(current) - set(settings) - RUNTIME_ONLY_TOP_LEVEL - MIGRATED_TOP_LEVEL
    assert not current_only, (
        f'current.json has top-level keys with no settings.json default and '
        f'no runtime-only exemption: {sorted(current_only)} -- add a default '
        'or, if genuinely runtime-only, add the key to RUNTIME_ONLY_TOP_LEVEL '
        'with the reason'
    )


@requires_current_json
def test_per_layer_key_parity():
    settings, current = _load_settings(), _load_current()
    drift = []
    for key in set(settings) & set(current):
        s_val, c_val = settings[key], current[key]
        if not (isinstance(s_val, dict) and isinstance(c_val, dict)):
            if isinstance(s_val, dict) != isinstance(c_val, dict):
                drift.append(f'{key}: dict in one file, {type(c_val).__name__} in the other')
            continue
        allowed = (
            RUNTIME_ONLY_PER_LAYER.get(key, set())
            | RETIRED_PER_LAYER.get(key, set())
            | RENAMED_PER_LAYER.get(key, set())
            | MIGRATED_PER_LAYER
        )
        current_only = set(c_val) - set(s_val) - allowed
        if current_only:
            drift.append(f'{key}: current-only sub-keys {sorted(current_only)}')
    assert not drift, (
        'per-layer schema drift: the runtime persisted keys with no '
        f'settings.json default and no RUNTIME_ONLY_PER_LAYER exemption: {drift}'
    )
