# Copyright (c) OpenMMLab. All rights reserved.
"""Serve monitoring independently of the inference API event loop."""
import asyncio
import re
from contextlib import ExitStack, asynccontextmanager
from threading import Event, Thread

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.routing import Mount

from lmdeploy.serve.core.health import EngineHealthMonitor
from lmdeploy.serve.utils.server_utils import AuthenticationMiddleware
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')
_THREAD_JOIN_TIMEOUT = 5


def mount_metrics(app: FastAPI, enable_metrics: bool):
    if not enable_metrics:
        return
    from prometheus_client import REGISTRY, make_asgi_app

    metrics_route = Mount('/metrics', make_asgi_app(registry=REGISTRY))
    # Avoid a 307 redirect for /metrics.
    metrics_route.path_regex = re.compile('^/metrics(?P<path>.*)$')
    app.routes.append(metrics_route)


@asynccontextmanager
async def server_on_thread(app: FastAPI,
                           *,
                           host: str,
                           port: int,
                           display_name: str,
                           ssl_keyfile: str | None = None,
                           ssl_certfile: str | None = None):
    """Own one auxiliary uvicorn.Server for a process's lifespan.

    The socket binds in the caller's loop so startup errors fail the API startup, while the server accepts connections
    on a daemon thread. Shared by the monitoring and hard-isolated management listeners.
    """
    config = uvicorn.Config(app,
                            host=host,
                            port=port,
                            loop='asyncio',
                            lifespan='off',
                            ws='none',
                            log_config=None,
                            ssl_keyfile=ssl_keyfile,
                            ssl_certfile=ssl_certfile,
                            timeout_graceful_shutdown=1)
    # Validate TLS and bind in the caller so startup errors fail the API startup.
    config.load()
    loop = asyncio.get_running_loop()
    # Use Uvicorn's address resolution and binding semantics without accepting
    # on the API loop. The thread owns its socket copies until exit.
    async with await loop.create_server(asyncio.Protocol, host, port, start_serving=False) as listener:
        server = uvicorn.Server(config)

        def run():
            try:
                with ExitStack() as stack:
                    sockets = [stack.enter_context(sock.dup()) for sock in listener.sockets]
                    server.run(sockets=sockets)
            finally:
                if not server.should_exit:
                    logger.error(f'{display_name} server exited unexpectedly.')

        thread = Thread(target=run, name=f'lmdeploy-{display_name.lower()}', daemon=True)
        thread.start()
        try:
            while not server.started:
                if not thread.is_alive():
                    raise RuntimeError(f'{display_name} server failed to start.')
                await asyncio.sleep(0.01)
            port = listener.sockets[0].getsockname()[1]
            yield port
        finally:
            server.should_exit = True
            # Bound the wait even if a handler blocks the thread's loop.
            thread.join(timeout=_THREAD_JOIN_TIMEOUT)
            if thread.is_alive():
                logger.error('%s thread did not stop within %s seconds; continuing engine cleanup.',
                             display_name, _THREAD_JOIN_TIMEOUT)


@asynccontextmanager
async def monitoring_server(health_monitor: EngineHealthMonitor,
                            *,
                            draining: Event,
                            host: str,
                            port: int,
                            enable_metrics: bool,
                            api_keys: list[str] | None = None,
                            ssl_keyfile: str | None = None,
                            ssl_certfile: str | None = None):
    """Own an optional monitoring listener for one API process's lifespan.

    The thread reads the shared Prometheus registry and health snapshots only; backend probes and metric updates remain
    on their original event loop.
    """
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get('/health')
    async def health():
        # Never wait for a backend probe on the potentially blocked API loop.
        data = health_monitor.snapshot(include_age=True)
        if draining.is_set():
            data.update(status='unhealthy', message='API server is shutting down.')
        status_code = 200 if data['status'] in ('healthy', 'sleeping') else 503
        return JSONResponse(data, status_code=status_code)

    mount_metrics(app, enable_metrics)
    if api_keys and (tokens := [key for key in api_keys if key]):
        app.add_middleware(AuthenticationMiddleware, tokens=tokens)

    async with server_on_thread(app,
                                host=host,
                                port=port,
                                display_name='Monitoring',
                                ssl_keyfile=ssl_keyfile,
                                ssl_certfile=ssl_certfile) as bound_port:
        logger.info('Monitoring server listening on %s:%s', host, bound_port)
        yield bound_port
