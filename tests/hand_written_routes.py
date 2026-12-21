# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What each hand-written route of ``rest/app.py`` carries, by its endpoint.

``tests/guards/test_a_hand_written_route_transports_one_member.py`` holds the
table equal to the application's routes; ``tests/api_reference.py`` reads it
to list a carried member's outcomes by the REST status each answers.
"""

from __future__ import annotations

from _lumascope.modules.lumascope_api.imaging import ImagingAPI
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest import live as rest_live

# A route that holds the server's own records, transporting no member.
SERVER = 'the server'
_FRAME_SUBSCRIPTION = (
    (ImagingAPI, 'add_frame_listener', rest_live.LiveView),
    (ImagingAPI, 'remove_frame_listener', rest_live.LiveView),
)

# Each hand-written route's endpoint, by its qualified name, and what it
# carries: (class, member, where the route's code reaches it -- None for
# the endpoint itself), or the server's own.
TRANSPORTS = {
    'build_app.<locals>.versions': SERVER,
    '_add_reference_page.<locals>.reference': SERVER,
    '_add_reference_page.<locals>.to_the_reference': SERVER,
    '_served_file.<locals>.file': SERVER,
    '_add_file_route.<locals>.download': ((ScopeSession, 'live_folder_path', None),),
    '_add_upload_route.<locals>.upload': ((ScopeSession, 'put_live_folder_file', None),),
    '_add_still_route.<locals>.still': ((ScopeSession, 'capture_still', None),),
    '_add_preview_route.<locals>.preview': ((ScopeSession, 'live_folder_preview', None),),
    '_add_live_routes.<locals>.watch': _FRAME_SUBSCRIPTION,
    '_add_live_routes.<locals>.snapshot': _FRAME_SUBSCRIPTION,
    '_add_event_route.<locals>.events': SERVER,
    '_add_event_route.<locals>.held': SERVER,
    '_add_handle_routes.<locals>.held': SERVER,
    '_add_handle_routes.<locals>.forget': SERVER,
    '_add_job_routes.<locals>.listing': SERVER,
    '_add_job_routes.<locals>.read': SERVER,
    '_add_job_routes.<locals>.stop': SERVER,
    '_add_job_routes.<locals>.delete': SERVER,
}


def called_by_a_route() -> frozenset[tuple[type, str]]:
    """The members a hand-written route calls itself, each ``(class, member)``, and so answers the outcomes of."""
    return frozenset(
        (cls, member)
        for carried in TRANSPORTS.values()
        if carried != SERVER
        for cls, member, where in carried
        if where is None
    )
