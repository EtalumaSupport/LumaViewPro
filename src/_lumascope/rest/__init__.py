# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The REST server: the declared API over HTTP, for a client on this computer or one ``rest_api`` admits.

A host beside ``ui/``: it reaches the scope only through the Session and
the members marked for the wire (``_lumascope.modules.api_surface``), in the forms
``_lumascope.modules.wire_encoding`` declares. A window imports only
``served``, which imports no third-party package, so the server's
dependencies (uvicorn, FastAPI, pydantic) load only when a host serves.
"""
