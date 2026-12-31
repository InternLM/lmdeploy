# Copyright (c) OpenMMLab. All rights reserved.
"""Management-plane placement and gating regressions.

Covers the gate matrix (loopback / bearer / insecure / 403), the three
``--management-api-mode`` placements, the ``/nodes`` auth-skip removal,
startup visibility warnings, audit logging, the separate-port server thread
lifecycle, and the zero-flag compatibility contract.
"""
import asyncio
import logging
import threading
import time

import httpx
import pytest
from fastapi import FastAPI

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.serve.managers import SessionManager
from lmdeploy.serve.openai.api_server import (
    ServerContext,
    validate_management_options,
    warn_management_exposure,
)
from lmdeploy.serve.openai.endpoints import create_openai_router
from lmdeploy.serve.openai.endpoints.management_app import (
    LoopDispatchedEngine,
    create_management_app,
    loop_bound_management_context,
    management_server,
)
from lmdeploy.serve.utils.server_utils import (
    AuthenticationMiddleware,
    ManagementGuardMiddleware,
    is_management_path,
)

REMOTE_HOST = ('10.0.0.5', 54321)
MGMT_KEY = 'mgmt-secret'
API_KEY = 'api-secret'


class FakeAsyncEngine:
    """Loopback-safe stand-in for AsyncEngine: only lifecycle state."""

    def __init__(self):
        self.backend = 'pytorch'
        self.backend_config = PytorchEngineConfig()
        self.session_mgr = SessionManager()
        self.epoch = 0
        self.model_name = 'model'
        self.is_sleeping = False
        self.sleeping_tags = set()
        self.update_params_calls = []

        class _Inner:

            def update_params(self, request):
                calls.append(request)

        calls = self.update_params_calls
        self.engine = _Inner()

    async def sleep(self, level, weight_version=None):
        self.is_sleeping = True
        self.sleeping_tags = {'weights', 'kv_cache'} if level >= 2 else {'kv_cache'}

    def wakeup(self, tags=None):
        self.is_sleeping = False
        self.sleeping_tags = set()

    def complete_weights_update(self):
        pass


@pytest.fixture
def context():
    ctx = ServerContext()
    ctx.async_engine = FakeAsyncEngine()
    return ctx


def _build_main_app(context,
                    *,
                    mode='auto',
                    management_keys=None,
                    api_keys=None,
                    allow_insecure_management=False,
                    with_auth_middleware=False):
    """Assemble the main app exactly as serve() does for the management
    plane."""
    app = FastAPI()
    app.include_router(create_openai_router(context, mode))
    if mode != 'off':
        # serve() adds the guard last, making it outermost.
        app.add_middleware(ManagementGuardMiddleware,
                           tokens=[*(management_keys or []), *(api_keys or [])],
                           allow_insecure_management=allow_insecure_management)
    if with_auth_middleware and api_keys:
        # serve() wiring: management paths are governed by the guard's union
        # token policy and skip the inference-facing auth middleware.
        app.add_middleware(AuthenticationMiddleware,
                           tokens=api_keys,
                           skip_predicate=is_management_path)
    return app


def _request(app, method, path, *, remote=False, **kwargs):
    """One request through the ASGI stack; httpx 0.29 transports are async-
    only."""
    transport = httpx.ASGITransport(app=app, client=REMOTE_HOST if remote else ('127.0.0.1', 123))

    async def run():
        async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(run())


def _get(app, path, *, remote=False, **kwargs):
    return _request(app, 'GET', path, remote=remote, **kwargs)


def _post(app, path, *, remote=False, **kwargs):
    return _request(app, 'POST', path, remote=remote, **kwargs)


# ---------------------------------------------------------------------------
# 1 & 10: zero-flag defaults keep same-host RL flows working (loopback).
# ---------------------------------------------------------------------------


def test_default_mode_loopback_rl_triple_is_unchanged(context):
    app = _build_main_app(context)
    assert _post(app, '/sleep', json={}).status_code == 200
    assert context.async_engine.is_sleeping
    response = _post(app, '/update_weights', json=dict(serialized_named_tensors='bucket', finished=True))
    assert response.status_code == 200, response.text
    assert _post(app, '/wakeup', json={}).status_code == 200
    assert not context.async_engine.is_sleeping
    assert len(context.async_engine.update_params_calls) == 1


def test_default_mode_read_endpoints_loopback(context):
    app = _build_main_app(context)
    assert _get(app, '/is_sleeping').status_code == 200
    assert _get(app, '/health').status_code == 503  # monitor unset, but reachable


# ---------------------------------------------------------------------------
# 2: gate matrix on the main port (auto) for remote sources.
# ---------------------------------------------------------------------------


def test_auto_mode_remote_without_key_gets_403_with_remediation(context):
    app = _build_main_app(context, management_keys=[MGMT_KEY], api_keys=[API_KEY])
    response = _post(app, '/sleep', remote=True, json={})
    assert response.status_code == 403
    body = response.json()
    assert body['error'] == 'management endpoint requires authentication for non-loopback clients'
    assert isinstance(body['remediation'], list) and body['remediation']
    assert any('--management-key' in step for step in body['remediation'])


def test_auto_mode_remote_management_key_bearer_passes(context):
    app = _build_main_app(context, management_keys=[MGMT_KEY])
    headers = {'Authorization': f'Bearer {MGMT_KEY}'}
    assert _post(app, '/sleep', remote=True, json={}, headers=headers).status_code == 200


def test_auto_mode_remote_api_key_bearer_passes(context):
    app = _build_main_app(context, api_keys=[API_KEY])
    headers = {'Authorization': f'Bearer {API_KEY}'}
    assert _post(app, '/sleep', remote=True, json={}, headers=headers).status_code == 200


def test_auto_mode_remote_wrong_bearer_gets_403(context):
    app = _build_main_app(context, management_keys=[MGMT_KEY])
    response = _post(app, '/sleep', remote=True, json={}, headers={'Authorization': 'Bearer wrong'})
    assert response.status_code == 403
    assert 'remediation' in response.json()


def test_auto_mode_distserve_paths_are_gated_too(context):
    app = _build_main_app(context, management_keys=[MGMT_KEY])
    response = _post(app, '/distserve/pd_control', remote=True, json={})
    assert response.status_code == 403
    assert 'remediation' in response.json()


def test_auto_mode_with_api_keys_both_key_sets_production_order(context):
    """Production middleware order (management guard outermost, bearer auth
    inner) with BOTH key sets configured: the documented matrix rules decide
    management access, and inference keeps the api_keys-only policy."""
    app = _build_main_app(context,
                          management_keys=[MGMT_KEY],
                          api_keys=[API_KEY],
                          with_auth_middleware=True)
    # Matrix rule 1: loopback is exempt on management endpoints.
    assert _post(app, '/sleep', json={}).status_code == 200
    # Remote without a bearer never reaches the auth middleware: guard 403.
    assert _post(app, '/sleep', json={}, remote=True).status_code == 403
    # A management-key bearer passes the guard; the auth middleware no longer
    # double-gates management paths with only --api-keys.
    assert _post(app,
                 '/sleep',
                 json={},
                 remote=True,
                 headers={'Authorization': f'Bearer {MGMT_KEY}'}).status_code == 200
    assert _post(app,
                 '/sleep',
                 json={},
                 remote=True,
                 headers={'Authorization': f'Bearer {API_KEY}'}).status_code == 200
    assert _post(app,
                 '/sleep',
                 json={},
                 remote=True,
                 headers={'Authorization': 'Bearer nope'}).status_code == 403
    # Inference policy preserved: only --api-keys authenticate /v1/models.
    assert _get(app, '/v1/models', remote=True).status_code == 401
    assert _get(app,
                '/v1/models',
                remote=True,
                headers={'Authorization': f'Bearer {MGMT_KEY}'}).status_code == 401
    assert _get(app,
                '/v1/models',
                remote=True,
                headers={'Authorization': f'Bearer {API_KEY}'}).status_code == 200


# ---------------------------------------------------------------------------
# 3: legacy escape hatch.
# ---------------------------------------------------------------------------


def test_allow_insecure_management_admits_remote_with_warning(context, caplog):
    app = _build_main_app(context, allow_insecure_management=True)
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        assert _post(app, '/sleep', remote=True, json={}).status_code == 200
    assert any('allow-insecure-management' in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# 4: off mode unmounts the management plane, inference still works.
# ---------------------------------------------------------------------------


def test_off_mode_management_is_404(context):
    app = _build_main_app(context, mode='off')
    assert _post(app, '/sleep', json={}).status_code == 404
    assert _post(app, '/update_weights', json=dict(serialized_named_tensors='b')).status_code == 404
    assert _post(app, '/distserve/pd_control', json={}).status_code == 404


# ---------------------------------------------------------------------------
# 5: separate-port hard isolation.
# ---------------------------------------------------------------------------


def test_separate_port_moves_management_off_main_port(context):
    main_app = _build_main_app(context, mode='separate-port', management_keys=[MGMT_KEY])
    management_app = create_management_app(context, management_keys=[MGMT_KEY])
    assert _post(main_app, '/sleep', json={}).status_code == 404
    assert _post(main_app, '/distserve/pd_control', json={}).status_code == 404
    assert _get(main_app, '/health').status_code == 503  # public /health stays
    assert _post(management_app, '/sleep', json={}).status_code == 200  # loopback, no header
    assert _get(management_app, '/health').status_code == 503


def test_separate_port_management_gates_remote_clients(context):
    management_app = create_management_app(context,
                                           management_keys=[MGMT_KEY],
                                           api_keys=[API_KEY],
                                           allow_insecure_management=False)
    assert _post(management_app, '/sleep', remote=True, json={}).status_code == 403
    headers = {'Authorization': f'Bearer {MGMT_KEY}'}
    assert _post(management_app, '/sleep', remote=True, json={}, headers=headers).status_code == 200
    api_headers = {'Authorization': f'Bearer {API_KEY}'}
    assert _post(management_app, '/sleep', remote=True, json={}, headers=api_headers).status_code == 200


def test_separate_port_requires_dedicated_port():
    with pytest.raises(ValueError, match='management-api-port is required'):
        validate_management_options(server_port=23333, monitoring_port=None,
                                    management_api_mode='separate-port', management_api_port=None)
    with pytest.raises(ValueError, match='differ from server_port'):
        validate_management_options(server_port=23333, monitoring_port=None,
                                    management_api_mode='separate-port', management_api_port=23333)
    with pytest.raises(ValueError, match='differ from monitoring_port'):
        validate_management_options(server_port=23333, monitoring_port=23334,
                                    management_api_mode='separate-port', management_api_port=23334)
    with pytest.raises(ValueError, match='between 1 and 65535'):
        validate_management_options(server_port=23333, monitoring_port=None,
                                    management_api_mode='separate-port', management_api_port=70000)
    with pytest.raises(ValueError, match='Unknown management-api-mode'):
        validate_management_options(server_port=23333, monitoring_port=None,
                                    management_api_mode='isolated', management_api_port=23334)
    # auto/off never demand a dedicated port.
    validate_management_options(server_port=23333, monitoring_port=None,
                                management_api_mode='auto', management_api_port=None)
    validate_management_options(server_port=23333, monitoring_port=23334,
                                management_api_mode='off', management_api_port=None)


# ---------------------------------------------------------------------------
# 6: /nodes auth-skip removal.
# ---------------------------------------------------------------------------


def test_nodes_prefix_no_longer_bypasses_authentication():
    middleware = AuthenticationMiddleware(app=None, tokens=['k'])
    assert '/nodes' not in middleware.skip_prefixes


def test_nodes_path_requires_bearer_with_api_keys():
    app = FastAPI()
    app.add_middleware(AuthenticationMiddleware, tokens=[API_KEY])
    assert _get(app, '/nodes/add').status_code == 401
    assert _get(app, '/nodes/add', headers={'Authorization': f'Bearer {API_KEY}'}).status_code == 404


# ---------------------------------------------------------------------------
# 7: startup visibility warnings.
# ---------------------------------------------------------------------------


def test_startup_warning_for_unauthenticated_remote_management(caplog):
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        warn_management_exposure(server_name='0.0.0.0', management_api_mode='auto',
                                 management_api_host='127.0.0.1', has_keys=False,
                                 allow_insecure_management=False)
    assert any('remotely reachable without authentication' in record.message for record in caplog.records)


def test_no_startup_warning_for_loopback_or_keyed_bindings(caplog):
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        warn_management_exposure(server_name='127.0.0.1', management_api_mode='auto',
                                 management_api_host='127.0.0.1', has_keys=False,
                                 allow_insecure_management=False)
        warn_management_exposure(server_name='0.0.0.0', management_api_mode='auto',
                                 management_api_host='127.0.0.1', has_keys=True,
                                 allow_insecure_management=False)
        warn_management_exposure(server_name='0.0.0.0', management_api_mode='off',
                                 management_api_host='127.0.0.1', has_keys=False,
                                 allow_insecure_management=False)
    assert not caplog.records


def test_insecure_flag_warns_at_startup(caplog):
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        warn_management_exposure(server_name='0.0.0.0', management_api_mode='auto',
                                 management_api_host='127.0.0.1', has_keys=False,
                                 allow_insecure_management=True)
    assert any('--allow-insecure-management' in record.message for record in caplog.records)


def test_separate_port_warning_follows_management_bind_host(caplog):
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        warn_management_exposure(server_name='127.0.0.1', management_api_mode='separate-port',
                                 management_api_host='0.0.0.0', has_keys=False,
                                 allow_insecure_management=False)
        assert any('remotely reachable without authentication' in record.message for record in caplog.records)
        caplog.clear()
        warn_management_exposure(server_name='0.0.0.0', management_api_mode='separate-port',
                                 management_api_host='127.0.0.1', has_keys=False,
                                 allow_insecure_management=False)
        assert not caplog.records


# ---------------------------------------------------------------------------
# 8: audit logging.
# ---------------------------------------------------------------------------


def test_management_requests_are_audited(context, caplog):
    app = _build_main_app(context, management_keys=[MGMT_KEY])
    headers = {'Authorization': f'Bearer {MGMT_KEY}'}
    with caplog.at_level(logging.INFO, logger='lmdeploy'):
        _post(app, '/sleep', remote=True, json={}, headers=headers)
    audit = [record for record in caplog.records if record.message.startswith('management ')]
    assert audit, 'expected an audit record for the management request'
    assert 'management POST /sleep from 10.0.0.5' in audit[-1].message


def test_inference_requests_are_not_audited(context, caplog):
    app = _build_main_app(context)
    with caplog.at_level(logging.INFO, logger='lmdeploy'):
        _get(app, '/v1/models')
    assert not [record for record in caplog.records if record.message.startswith('management ')]


# ---------------------------------------------------------------------------
# 9: separate-port server lifecycle.
# ---------------------------------------------------------------------------


def test_sigterm_capture_exits_cleanly():
    """Uvicorn >= 0.30 replays captured signals after graceful shutdown (exit
    143 by design); the API server overrides this so a requested stop ends with
    exit code 0."""
    import signal

    import uvicorn

    from lmdeploy.serve.openai.api_server import APIServer

    server = APIServer(uvicorn.Config(app=FastAPI(), host='127.0.0.1', port=0, log_config=None),
                       draining=threading.Event())
    original = signal.getsignal(signal.SIGTERM)
    handler = server.handle_exit
    with server.capture_signals():
        assert signal.getsignal(signal.SIGTERM) == handler
        server.handle_exit(signal.SIGTERM, None)
    assert signal.getsignal(signal.SIGTERM) is original
    assert not getattr(server, '_captured_signals', [])


def test_management_server_thread_lifecycle(context):
    management_app = create_management_app(context, management_keys=[MGMT_KEY])

    async def run():
        async with management_server(management_app, host='127.0.0.1', port=0) as port:
            thread = next(t for t in threading.enumerate() if t.name == 'lmdeploy-management')
            assert thread.daemon
            async with httpx.AsyncClient() as client:
                # A real loopback socket connection without any header.
                response = await client.post(f'http://127.0.0.1:{port}/sleep', json={})
                assert response.status_code == 200
        assert not thread.is_alive()

    asyncio.run(run())


def test_management_thread_dispatches_engine_ops_to_owner_loop(context):
    """Separate-port loop-boundary regression: engine coroutines issued from
    the management listener run on the engine-owner loop (where the MP/ZMQ
    listeners live), the owner loop keeps serving inference while the engine
    sleeps, and a staged wakeup brings inference back —
    inference -> sleep -> staged wakeup -> inference."""

    class ZmqStyleEngine(FakeAsyncEngine):
        """Fake engine whose async sleep models an owner-loop RPC."""

        def __init__(self):
            super().__init__()
            self.owner_thread = None
            self.inference_log = []
            self.wake_log = []

        async def sleep(self, level, weight_version=None):
            self.owner_thread = threading.current_thread().name
            await asyncio.sleep(0.15)  # engine-side work happens on the owner loop
            self.is_sleeping = True
            self.sleeping_tags = {'weights', 'kv_cache'} if level >= 2 else {'kv_cache'}

        def wakeup(self, tags=None):
            self.wake_log.append(tags)
            if tags == ['weights']:
                time.sleep(0.15)  # weights load keeps the engine unavailable a while
                self.sleeping_tags = {'kv_cache'}
            else:
                self.is_sleeping = False
                self.sleeping_tags = set()

        async def inference(self):
            self.inference_log.append('rejected' if self.is_sleeping else 'ok')
            await asyncio.sleep(0.02)
            if self.is_sleeping:
                raise RuntimeError('engine is sleeping')

    zmq_engine = ZmqStyleEngine()
    context.async_engine = zmq_engine
    status = []
    stop = threading.Event()

    def mgmt_client(url):
        headers = {'Authorization': f'Bearer {MGMT_KEY}'}
        with httpx.Client(timeout=30) as client:
            status.append(client.post(f'{url}/sleep?level=2', json={}, headers=headers).status_code)
            status.append(client.post(f'{url}/wakeup?tags=weights', json={}, headers=headers).status_code)
            status.append(client.post(f'{url}/wakeup?tags=kv_cache', json={}, headers=headers).status_code)
        stop.set()

    async def main():
        owner_loop = asyncio.get_running_loop()
        bound_context = loop_bound_management_context(context, owner_loop)
        assert isinstance(bound_context.async_engine, LoopDispatchedEngine)
        app = create_management_app(bound_context, management_keys=[MGMT_KEY])
        async with management_server(app, host='127.0.0.1', port=0) as port:
            threading.Thread(target=mgmt_client, args=(f'http://127.0.0.1:{port}', ),
                             daemon=True).start()

            async def ticker():
                while not stop.is_set():
                    try:
                        await zmq_engine.inference()
                    except RuntimeError:
                        pass
                    await asyncio.sleep(0.02)

            tick_task = asyncio.create_task(ticker())
            while not stop.is_set():
                await asyncio.sleep(0.05)
            await tick_task
            await zmq_engine.inference()  # one tick after the staged wakeup finished

    asyncio.run(main())

    assert status == [200, 200, 200]
    # sleep ran on the owner loop's thread, not on the management listener thread
    assert zmq_engine.owner_thread == 'MainThread'
    # staged wakeup crossed the boundary in client-driven order
    assert zmq_engine.wake_log == [['weights'], ['kv_cache']]
    # inference: served before sleep, rejected while asleep, resumed after
    assert 'ok' in zmq_engine.inference_log
    assert 'rejected' in zmq_engine.inference_log
    assert zmq_engine.inference_log[-1] == 'ok'
    assert not zmq_engine.is_sleeping


# ---------------------------------------------------------------------------
# mode plumbing.
# ---------------------------------------------------------------------------


def test_management_host_defaults_to_loopback():
    import inspect

    from lmdeploy.serve.openai.api_server import serve

    params = inspect.signature(serve).parameters
    assert params['management_api_host'].default == '127.0.0.1'
    assert params['management_api_mode'].default == 'auto'
    assert params['management_api_port'].default is None
    assert params['allow_insecure_management'].default is False


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match='Unknown management-api-mode'):
        create_openai_router(ServerContext(), 'hardened')
