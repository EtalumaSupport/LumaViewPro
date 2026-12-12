# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Settings for a factory-built session, the shipped template under a test's overrides.

A session's factory completes the dict it is handed from the shipped
template, as the file's preparation does, so a test may hand it any
dict. ``complete_settings`` is the convenience for a test that wants the
template's values with a few of its own laid over, said by name, and the
fast simulator tier the suite runs on. Its live folder is a fresh
temporary one unless the test names its own: the template's is relative
to the installation, and the door would create it under the checkout.
Its objective is confirmed, as on an installed scope, unless the test
names ``objective_confirmed`` itself: a test of a new install, which
the template is, hands ``objective_confirmed=None``.

The template is read through ``settings_init.load_template``, the one
read of it, so what the application sees of the template the fixtures
see too.
"""

import copy
import inspect
import json
import logging
import pathlib
import shutil
import tempfile

from _lumascope.modules import settings_init, settings_paths
from _lumascope.modules.python_values import python_values
from _lumascope.modules.scope_session import ScopeSession

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_TEMPLATE = _REPO_ROOT / 'data' / 'settings.json'
_LOGGER = logging.getLogger('tests.settings_fixtures')

# Where a fixture's live folders go: the test session's temporary root,
# set by ``tests/conftest.py`` for the session, else the system's.
LIVE_FOLDER_ROOT: pathlib.Path | None = None


def shipped_template() -> dict:
    """The shipped template as the application reads it."""
    return settings_init.load_template(_LOGGER, str(_TEMPLATE))


def offered_by(channel: str, block: dict) -> dict:
    """``block`` without the channel fields ``channel``'s template block does not carry.

    A channel offers only the controls its template block carries (no
    False Color or composite threshold on transmitted light), and a dict handed to a session carrying another is
    refused ``'not_offered'``; a test building every channel's block from
    one shape cuts each to its channel's here.
    """
    from _lumascope.modules.protocol import ChannelSettings

    carried = shipped_template()[channel].keys()
    return {
        key: value
        for key, value in block.items()
        if key not in ChannelSettings.__dataclass_fields__ or key in carried
    }


def quick_enhance_settings(**changes):
    """Quick Enhance's settings with the template's switches, under a test's changes said by name.

    The switches have no default of their own: the template is their one
    home, so a test reads them from it as the application does.
    """
    from _lumascope.modules.quick_enhance import QuickEnhanceSettings

    return QuickEnhanceSettings(**{**shipped_template()['quick_enhance'], **changes})


def installation_of_its_own() -> pathlib.Path:
    """A folder holding a copy of the repo's ``data/``, for a real scope a test builds.

    A real scope takes its installation's instance lock (``lvp_lock_port``),
    so one built on the repo's own folder meets a LumaViewPro running on
    this machine, and another worker's real scope. The copy's
    ``current.json`` names port 0, which binds an ephemeral port of its own:
    it meets neither, and leaves no gap between finding a free port and
    binding it. A developer's own ``current.json`` is left out of the copy.
    """
    root = pathlib.Path(tempfile.mkdtemp(prefix='installation_', dir=LIVE_FOLDER_ROOT))
    shutil.copytree(
        _REPO_ROOT / 'data', root / 'data', ignore=shutil.ignore_patterns('current.json')
    )
    (root / 'data' / 'current.json').write_text(json.dumps({'lvp_lock_port': 0}))
    return root


def _fresh_live_folder() -> str:
    root = LIVE_FOLDER_ROOT or pathlib.Path(tempfile.mkdtemp(prefix='lvp_live_folders_'))
    return tempfile.mkdtemp(prefix='live_', dir=root)


def installed_confirmation(settings: dict) -> str | None:
    # What an installed scope holds once a person has answered the objective
    # question for its light path: on a turret model, that it was a turret's;
    # without one, the objective the person confirmed, the stored one.
    from _lumascope.modules.channel_record import load_scope_models
    from _lumascope.modules.objectives_loader import OBJECTIVE_CONFIRMED_ON_A_TURRET

    entry = load_scope_models(str(_REPO_ROOT / 'data' / 'scopes.json')).get(settings['microscope'])
    if entry is not None and entry.has_turret:
        return OBJECTIVE_CONFIRMED_ON_A_TURRET
    return settings['objective_id']


def complete_settings(**overrides) -> dict:
    """The shipped template with ``overrides`` laid over it, as an installed scope.

    Overrides win at every depth; keys the overrides lack come from the
    template, except ``objective_confirmed``: without an override it is
    the confirmation an installed scope of the settings' model holds, so
    the scope comes up on the settings' objective. A test of a new
    install hands ``objective_confirmed=None``, the template's. Turret
    slot keys are normalized to ints on both sides BEFORE the merge --
    merged afterwards, the template's string keys would sit beside an
    int-keyed override and the later normalization would let the
    template's ``None`` win.
    """
    merged = copy.deepcopy(overrides)
    template = shipped_template()
    # The template ships the realistic tier; the suite runs the fast one
    # unless a test asks for another by name. Moving a test class to the
    # firmware or realistic tier is a decision taken per class, not by the
    # template.
    template['simulator_tier'] = 'fast'
    if 'live_folder' not in merged:
        merged['live_folder'] = _fresh_live_folder()
    settings_init._normalize_turret_slot_keys(merged)
    settings_init._normalize_turret_slot_keys(template)
    settings_init._deep_merge_defaults(merged, template)
    if 'objective_confirmed' not in overrides:
        merged['objective_confirmed'] = installed_confirmation(merged)
    return merged


def settings_writer(settings: dict):
    """An ``set_setting(path, value)`` for a fake context holding ``settings``.

    A GUI unit test stands a ``SimpleNamespace`` in for the context; the
    widget under test now writes through ``ctx.set_setting``. This does
    to ``settings`` what ``ScopeSession.set_setting`` does to the live
    dict -- the same check against the shipped template, then the store --
    so a widget that writes a path the Session would refuse fails here too.
    """
    template = shipped_template()

    def set_setting(path: str, value: object) -> None:
        # As the Session's: a closed set's member is written as its plain string.
        value = python_values(value)
        settings_paths.check_write(template, path, value)
        *blocks, leaf = path.split('.')
        holder = settings
        for block in blocks:
            holder = holder[block]
        holder[leaf] = value

    return set_setting


def _channel_writer(settings: dict, member):
    """A fake of the Session's channel writer ``member`` over ``settings``: its fields, each judged then stored.

    A field ``member`` does not take is refused as the member refuses it,
    a ``TypeError``, so a widget that writes a field through the other
    writer fails here too.
    """
    template = shipped_template()
    taken = {
        name
        for name, parameter in inspect.signature(member).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    }

    def write(channel: str, **fields: object) -> None:
        not_taken = sorted(set(fields) - taken)
        if not_taken:
            raise TypeError(f'{member.__name__}() got unexpected keyword arguments {not_taken}')
        for field, value in fields.items():
            value = python_values(value)
            path = f'{channel}.{field}'
            settings_paths.check_value(template, path, value)
            *blocks, leaf = path.split('.')
            holder = settings
            for block in blocks:
                holder = holder[block]
            holder[leaf] = value

    return write


def channel_settings_writer(settings: dict):
    """A ``set_channel_settings(channel, **fields)`` for a fake context holding ``settings``.

    What ``ScopeSession.set_channel_settings`` does to the live dict: each
    field judged against the shipped template at its key, the field's own
    name, then stored, so a widget
    that writes a value the Session would refuse fails here too. A channel's
    path is the Session's member's, which ``settings_writer`` refuses.
    """
    return _channel_writer(settings, ScopeSession.set_channel_settings)


def channel_stimulation_writer(settings: dict):
    """A ``set_channel_stimulation(channel, **fields)`` for a fake context holding ``settings``.

    As ``channel_settings_writer``, for the stimulation fields, which
    ``ScopeSession.set_channel_stimulation`` alone writes.
    """
    return _channel_writer(settings, ScopeSession.set_channel_stimulation)


def as_channel_writes(set_setting):
    """A ``set_channel_settings(channel, **fields)`` for a fake context: each field one ``set_setting`` of its path.

    The widget under test writes a channel's settings through
    ``ScopeSession.set_channel_settings``; this hands each field to the fake
    context's path writer at its key, the field's own name, so a rig's
    record of ``(path, value)`` writes holds as before.
    """

    def set_channel_settings(channel: str, **fields: object) -> None:
        for field, value in fields.items():
            set_setting(f'{channel}.{field}', value)

    return set_channel_settings


def protocol_filepath_writer(settings: dict):
    """A ``set_protocol_filepath(file_path)`` for a fake context holding ``settings``."""

    def set_protocol_filepath(file_path: str) -> None:
        settings['protocol']['filepath'] = file_path

    return set_protocol_filepath
