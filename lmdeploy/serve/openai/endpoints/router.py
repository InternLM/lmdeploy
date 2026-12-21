# Copyright (c) OpenMMLab. All rights reserved.
"""Router assembly for OpenAI-compatible and LMDeploy endpoints."""

from fastapi import APIRouter

from .. import chat_completions
from . import auxiliary, completions, decisions, distserve, generate, management, models

MANAGEMENT_API_MODES = ('auto', 'separate-port', 'off')


def create_openai_router(server_context, management_api_mode: str = 'auto') -> APIRouter:
    """Create a router containing all legacy API-server endpoints.

    ``management_api_mode`` places the management plane:

    - ``auto``: management + PD control-plane endpoints stay on the main port,
      behind ``ManagementGuardMiddleware``.
    - ``separate-port``: nothing management-related mounts here; the dedicated
      management app (see ``management_app.create_management_app``) owns them.
    - ``off``: management endpoints are not mounted at all (404).
    """
    if management_api_mode not in MANAGEMENT_API_MODES:
        raise ValueError(f'Unknown management-api-mode: {management_api_mode!r}. '
                         f'Expected one of {MANAGEMENT_API_MODES}.')
    router = APIRouter()
    models.register(router, server_context)
    management.register_health(router, server_context)
    chat_completions.register(router, server_context)
    completions.register(router, server_context)
    generate.register(router, server_context)
    auxiliary.register(router, server_context)
    decisions.register(router, server_context)
    if management_api_mode == 'auto':
        management.register(router, server_context)
        distserve.register(router, server_context)
    return router
