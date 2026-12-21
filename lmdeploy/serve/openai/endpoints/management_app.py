# Copyright (c) OpenMMLab. All rights reserved.
"""Standalone management-plane application for hard port isolation.

Used by ``--management-api-mode separate-port``: the management and PD
control-plane endpoints move off the public inference port onto a dedicated
listener (loopback by default), gated by the same
``ManagementGuardMiddleware`` matrix as ``auto`` mode.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI

from lmdeploy.serve.monitoring import server_on_thread
from lmdeploy.serve.utils.server_utils import ManagementGuardMiddleware
from lmdeploy.utils import get_logger

from . import distserve, management

logger = get_logger('lmdeploy')


def create_management_app(server_context,
                          *,
                          management_keys: list[str] | None = None,
                          api_keys: list[str] | None = None,
                          allow_insecure_management: bool = False) -> FastAPI:
    """Build the hard-isolated management app.

    Shares the same ``server_context`` as the inference app — engine
    references are shared, never deep-copied. ``/health`` is included so the
    management listener is self-sufficient for load-balancer probes; the
    public port keeps serving it too.
    """
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    router = APIRouter()
    management.register_health(router, server_context)
    management.register(router, server_context)
    distserve.register(router, server_context)
    app.include_router(router)
    tokens = [token for token in (*(management_keys or []), *(api_keys or [])) if token]
    app.add_middleware(ManagementGuardMiddleware,
                       tokens=tokens,
                       allow_insecure_management=allow_insecure_management)
    return app


@asynccontextmanager
async def management_server(app: FastAPI,
                            *,
                            host: str,
                            port: int,
                            ssl_keyfile: str | None = None,
                            ssl_certfile: str | None = None):
    """Own the hard-isolated management listener for one API process's
    lifespan.

    Binds in the caller's loop (startup errors fail API startup), accepts on a daemon thread, and shuts the thread down
    on exit.
    """
    async with server_on_thread(app,
                                host=host,
                                port=port,
                                display_name='Management',
                                ssl_keyfile=ssl_keyfile,
                                ssl_certfile=ssl_certfile) as bound_port:
        logger.info('Management server listening on %s:%s', host, bound_port)
        yield bound_port
