# Copyright (c) OpenMMLab. All rights reserved.
# yapf: disable
from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import replace
from threading import Event
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:

    from lmdeploy.serve.parsers import ResponseParser

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from lmdeploy._logging import configure_uvicorn_logging
from lmdeploy.archs import get_model_arch, get_task
from lmdeploy.messages import (
    PytorchEngineConfig,
    SpeculativeConfig,
    TurbomindEngineConfig,
)
from lmdeploy.metrics.metrics_processor import metrics_processor
from lmdeploy.model import ChatTemplateConfig
from lmdeploy.serve.anthropic import create_anthropic_router
from lmdeploy.serve.core import AsyncEngine, EngineHealthMonitor
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.core.generation_config import (
    resolve_default_gen_config,
)
from lmdeploy.serve.monitoring import monitoring_server, mount_metrics
from lmdeploy.serve.openai.endpoints import MANAGEMENT_API_MODES, create_openai_router
from lmdeploy.serve.openai.endpoints.management_app import (
    create_management_app,
    loop_bound_management_context,
    management_server,
)
from lmdeploy.serve.openai.responses import create_responses_router
from lmdeploy.serve.openai.utils import get_model_list
from lmdeploy.serve.utils.server_utils import (
    AuthenticationMiddleware,
    DecisionOnlyMiddleware,
    EngineSleepingMiddleware,
    ManagementGuardMiddleware,
    is_management_path,
    protocol_error_response,
)
from lmdeploy.utils import get_logger, get_model

if TYPE_CHECKING:
    from lmdeploy.serve.managers import Session

# yapf: enable

logger = get_logger('lmdeploy')


class _TracingFastAPI(FastAPI):
    """Keep the FastAPI interface while tracing the complete ASGI stack."""

    def build_middleware_stack(self):
        """Observe framework error responses outside ServerErrorMiddleware."""
        from lmdeploy.serve.observability.request_trace import RequestTraceMiddleware

        return RequestTraceMiddleware(super().build_middleware_stack())


class ServerContext:
    """Runtime dependencies and state shared by serving endpoints."""

    def __init__(self):
        self.async_engine: AsyncEngine | None = None
        self.health_monitor: EngineHealthMonitor | None = None
        self.draining = Event()
        self.proxy_url: str | None = None
        self.api_server_url: str | None = None
        self.api_keys: list[str] | None = None
        self.allow_terminate_by_client = False
        self.enable_abort_handling = False
        self.response_parser_cls: type[ResponseParser] | None = None
        self.default_gen_config: dict = {}
        # A successfully initialized context enables decision scoring; otherwise the endpoint returns 503.
        self.decision_context = None

    @property
    def engine_config(self):
        return self.async_engine.backend_config

    @property
    def session_manager(self):
        return self.async_engine.session_mgr

    def create_session(self, user_session_id: int | None = None) -> Session:
        session_mgr = self.session_manager
        if user_session_id is None or user_session_id == -1:
            # user doesn't input session_id, so we need to generate a new one
            session = session_mgr.get()
        else:
            # find the inside session_id by user_session_id, create a new one
            # if it doesn't exist and update the user_session_id_map
            session_id = session_mgr.map_user_session_id(user_session_id)
            session = session_mgr.get(session_id)
        # Stamp epoch for ``stop_all_session`` / ``abort_all`` coordination in ``AsyncEngine.generate``.
        session.epoch = self.async_engine.epoch
        return session

    def find_session(self, user_session_id: int) -> Session | None:
        """Find the session by user_session_id.

        Users cannot access inner session_id directly.
        """
        session_mgr = self.session_manager
        session_id = session_mgr.user_session_id_map.get(user_session_id, None)
        if session_id is None:
            return None
        return session_mgr.get(session_id, create_if_not_exists=False)


class APIServer(uvicorn.Server):
    """Publish frontend shutdown before Uvicorn stops accepting connections,
    and terminate with a clean exit code on SIGINT/SIGTERM."""

    def __init__(self, config: uvicorn.Config, draining: Event):
        super().__init__(config)
        self.draining = draining

    async def shutdown(self, sockets=None):
        self.draining.set()
        await super().shutdown(sockets=sockets)

    @contextmanager
    def capture_signals(self):
        """Capture SIGINT/SIGTERM like Uvicorn, but never replay them.

        Uvicorn >= 0.30 re-raises captured signals after graceful shutdown so shells observe a 128+signum death (143 for
        SIGTERM). Deployment tooling tells a requested stop from a crash by the exit code, so restore the previous
        handlers and return once shutdown completed.
        """
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        handled = (signal.SIGINT, signal.SIGTERM)
        original_handlers = {sig: signal.signal(sig, self.handle_exit) for sig in handled}
        try:
            yield
        finally:
            for sig, handler in original_handlers.items():
                signal.signal(sig, handler)
            captured = getattr(self, '_captured_signals', None)
            if captured:
                captured.clear()


def handle_torchrun():
    """To disable mmengine logging logic when using torchrun."""

    def dummy_get_device_id():
        return 0

    if int(os.environ.get('LOCAL_RANK', -1)) > 0:
        from lmdeploy.vl.model.utils import _set_func

        # the replacement can't be recovered
        _set_func('mmengine.logging.logger._get_device_id',
                  dummy_get_device_id)


def register_to_proxy(context: ServerContext):
    """Register the API server with its proxy, when configured."""
    async_engine = context.async_engine
    if context.proxy_url is None:
        return
    elif getattr(async_engine.engine, 'is_dummy', False):
        logger.info('Dummy node started')
        return
    try:
        import requests
        engine_config = context.engine_config
        engine_role = engine_config.role.value if hasattr(
            engine_config, 'role') else 1
        url = f'{context.proxy_url}/nodes/add'
        data = {
            'url': context.api_server_url,
            'status': {
                'models': get_model_list(context),
                'role': engine_role
            }
        }
        headers = {
            'accept': 'application/json',
            'Content-Type': 'application/json'
        }
        if context.api_keys:
            # Keep the worker reachable when the API server runs with --api-keys.
            headers['Authorization'] = f'Bearer {context.api_keys[0]}'
        response = requests.post(url, headers=headers, json=data)

        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code,
                                detail=response.text)
    except Exception as e:
        logger.error(f'Service registration failed: {e}')


async def validation_exception_handler(request: Request,
                                       exc: RequestValidationError):
    """Handler for RequestValidationError."""
    first_error = next(iter(exc.errors()), {})
    if not isinstance(first_error, dict):
        first_error = {'msg': str(first_error)}
    location = '.'.join(str(part) for part in first_error.get('loc', ())
                        if part != 'body')
    detail = first_error.get('msg', 'Invalid request body.')
    message = f'{location}: {detail}' if location else detail
    error = RequestError(ErrorCode.INVALID_REQUEST, message)
    return protocol_error_response(request.url.path, error)


class ConcurrencyLimitMiddleware(BaseHTTPMiddleware):

    def __init__(self, app: FastAPI, max_concurrent_requests: int):
        super().__init__(app)
        self.semaphore = asyncio.Semaphore(max_concurrent_requests)

    async def dispatch(self, request: Request, call_next):
        async with self.semaphore:
            response = await call_next(request)
            return response


_DEEPSEEK_PARSERS = {'DeepseekV41ForCausalLM': 'deepseek-v41', 'DeepseekV4ForCausalLM': 'deepseek-v4'}


def set_parsers(context: ServerContext,
                reasoning_parser_name: str | None = None,
                tool_parser_name: str | None = None,
                **kwargs):
    from lmdeploy.serve.parsers import ResponseParserManager
    name = 'default'
    arch = context.async_engine.arch
    if arch == 'GptOssForCausalLM':
        name = 'gpt-oss'
    elif arch in _DEEPSEEK_PARSERS:
        from lmdeploy.serve.parsers.deepseek_recipe_response_parser import get_recipe_parser
        compatible = (None, 'default', 'deepseek-v41', 'deepseek-v4')
        if reasoning_parser_name in compatible and tool_parser_name in compatible and get_recipe_parser() is not None:
            name = 'deepseek-recipe'
        else:
            if reasoning_parser_name == 'default':
                reasoning_parser_name = _DEEPSEEK_PARSERS[arch]
            if tool_parser_name == 'default':
                tool_parser_name = _DEEPSEEK_PARSERS[arch]
    cls = ResponseParserManager.get(name)
    if cls is None:
        raise ValueError(
            f'The response parser {name} is not in the parser list: '
            f'{ResponseParserManager.module_dict.keys()}')
    if arch in _DEEPSEEK_PARSERS:
        # Parser configuration lives on the class. Keep it local to this server.
        cls = type(cls.__name__, (cls,), {})
    tokenizer = context.async_engine.tokenizer.model.model
    cls.set_parsers(reasoning_parser_name=reasoning_parser_name,
                    tool_parser_name=tool_parser_name,
                    tokenizer=tokenizer,
                    **({'model_arch': arch} if name == 'deepseek-recipe' else {}))
    context.response_parser_cls = cls


def _normalize_keys(keys: str | list[str] | None) -> list[str] | None:
    """Accept a single comma-separated string, space-separated CLI values, or
    an already-split list."""
    if keys is None:
        return None
    items = [keys] if isinstance(keys, str) else list(keys)
    normalized = [key.strip() for item in items for key in str(item).split(',') if key.strip()]
    return normalized or None


def _is_loopback_host(host: str | None) -> bool:
    """Whether a configured bind host only exposes the machine itself."""
    return host in ('127.0.0.1', '::1', 'localhost')


def validate_management_options(*,
                                server_port: int,
                                monitoring_port: int | None,
                                management_api_mode: str,
                                management_api_port: int | None) -> None:
    """Validate the management-plane placement options at startup."""
    if management_api_mode not in MANAGEMENT_API_MODES:
        raise ValueError(f'Unknown management-api-mode: {management_api_mode!r}. '
                         f'Expected one of {MANAGEMENT_API_MODES}.')
    if management_api_mode != 'separate-port':
        return
    if management_api_port is None:
        raise ValueError('--management-api-port is required when --management-api-mode=separate-port')
    if not 1 <= management_api_port <= 65535:
        raise ValueError('management_api_port must be between 1 and 65535')
    if management_api_port == server_port:
        raise ValueError('management_api_port must differ from server_port')
    if monitoring_port is not None and management_api_port == monitoring_port:
        raise ValueError('management_api_port must differ from monitoring_port')


def warn_management_exposure(*,
                             server_name: str,
                             management_api_mode: str,
                             management_api_host: str,
                             has_keys: bool,
                             allow_insecure_management: bool) -> None:
    """Startup visibility for management reachability.

    Log-only, never blocks.
    """
    if management_api_mode == 'off':
        return
    bind_host = management_api_host if management_api_mode == 'separate-port' else server_name
    if allow_insecure_management:
        logger.warning(
            '--allow-insecure-management restores legacy unauthenticated remote access to '
            'management endpoints; anyone who can reach %s can update weights or sleep the '
            'engine.', bind_host)
        return
    if not has_keys and not _is_loopback_host(bind_host):
        logger.warning(
            'management endpoints are remotely reachable without authentication; this was '
            'the legacy default. Set --management-key, --allow-insecure-management, or '
            '--management-api-mode=off.')


def create_lifespan_handler(backend_config: PytorchEngineConfig
                            | TurbomindEngineConfig | None,
                            async_engine: AsyncEngine,
                            context: ServerContext,
                            monitoring_config: dict | None = None,
                            management_config: dict | None = None):
    """Factory function to create a lifespan handler."""
    enable_metrics = backend_config is not None and backend_config.enable_metrics

    @asynccontextmanager
    async def lifespan_handler(app: FastAPI):
        task = None
        health_monitor = EngineHealthMonitor(async_engine)
        context.health_monitor = health_monitor
        try:
            async_engine.start_loop(asyncio.get_running_loop(), use_async_api=True)
            if enable_metrics:
                metrics_processor.start_metrics_handler(
                    enable_metrics=True,
                    is_serving=lambda: not async_engine.is_sleeping and not context.draining.is_set())
                log_interval = 10.

                async def _force_log():
                    while True:
                        await asyncio.sleep(log_interval)

                        # periodically update schedule metrics, as they change less frequently than iteration stats
                        try:
                            schedule_metrics = await async_engine.get_schedule_metrics()
                            await metrics_processor.update_schedule_stats(schedule_metrics)
                            await async_engine.do_log_stats()
                        except Exception:
                            metrics_processor.record_failure('schedule')
                            logger.exception('Scheduler metrics update failed, retrying on the next poll.')

                task = asyncio.create_task(_force_log())

            async with AsyncExitStack() as stack:
                if monitoring_config is not None:
                    await stack.enter_async_context(monitoring_server(
                        health_monitor,
                        draining=context.draining,
                        enable_metrics=enable_metrics,
                        **monitoring_config))
                if management_config is not None:
                    # Engine and health monitor are live by now; the hard-isolated
                    # management app shares this context (T4 ordering). Engine
                    # operations from the management listener are dispatched back
                    # to this loop, which owns the engine and its MP/ZMQ listeners.
                    management_app = create_management_app(
                        loop_bound_management_context(context, asyncio.get_running_loop()),
                        management_keys=management_config['management_keys'],
                        api_keys=management_config['api_keys'],
                        allow_insecure_management=management_config['allow_insecure_management'])
                    await stack.enter_async_context(management_server(
                        management_app,
                        host=management_config['host'],
                        port=management_config['port'],
                        ssl_keyfile=management_config['ssl_keyfile'],
                        ssl_certfile=management_config['ssl_certfile']))
                health_monitor.start()
                register_to_proxy(context)
                yield
        finally:
            await health_monitor.stop()
            if context.health_monitor is health_monitor:
                context.health_monitor = None
            if task:
                task.cancel()
            await metrics_processor.stop_metrics_handler()
            async_engine.close()

    return lifespan_handler


def serve(model_path: str,
          model_name: str | None = None,
          backend: Literal['turbomind', 'pytorch'] = 'turbomind',
          backend_config: PytorchEngineConfig | TurbomindEngineConfig
          | None = None,
          chat_template_config: ChatTemplateConfig | None = None,
          server_name: str = '0.0.0.0',
          server_port: int = 23333,
          allow_origins: list[str] = ['*'],
          allow_credentials: bool = True,
          allow_methods: list[str] = ['*'],
          allow_headers: list[str] = ['*'],
          log_level: str = 'ERROR',
          api_keys: list[str] | str | None = None,
          ssl: bool = False,
          proxy_url: str | None = None,
          max_log_len: int | None = None,
          disable_fastapi_docs: bool = False,
          max_concurrent_requests: int | None = None,
          trust_remote_code: bool = False,
          reasoning_parser: str | None = None,
          tool_call_parser: str | None = None,
          allow_terminate_by_client: bool = False,
          enable_abort_handling: bool = False,
          speculative_config: SpeculativeConfig | None = None,
          allowed_media_domains: list[str] | None = None,
          generation_config: str = 'auto',
          task: str | None = None,
          decision_temperature: float | None = None,
          monitoring_port: int | None = None,
          management_api_mode: str = 'auto',
          management_key: str | list[str] | None = None,
          management_api_host: str = '127.0.0.1',
          management_api_port: int | None = None,
          allow_insecure_management: bool = False,
          **kwargs):
    """An example to perform model inference through the command line
    interface.

    Args:
        model_path (str): the path of a model.
            It could be one of the following options:
                - i) A local directory path of a turbomind model which is
                    converted by `lmdeploy convert` command or download from
                    ii) and iii).
                - ii) The model_id of a lmdeploy-quantized model hosted
                    inside a model repo on huggingface.co, such as
                    "lmdeploy/llama2-chat-70b-4bit", etc.
                - iii) The model_id of a model hosted inside a model repo
                    on huggingface.co, such as "internlm/internlm2-chat-7b",
                    "Qwen/Qwen2.5-7B-Instruct"
                    and so on.
        model_name (str): the name of the served model. It can be accessed
            by the RESTful API `/v1/models`. If it is not specified,
            `model_path` will be adopted
        backend (str): either `turbomind` or `pytorch` backend. Default to
            `turbomind` backend.
        backend_config (TurbomindEngineConfig | PytorchEngineConfig): beckend
            config instance. Default to none.
        chat_template_config (ChatTemplateConfig): chat template configuration
            Default to None.
        server_name (str): host ip for serving
        server_port (int): server port
        monitoring_port (int | None): Optional port for a monitoring thread serving
            /health and /metrics independently of the inference API event loop.
        tp (int): tensor parallel
        allow_origins (list[str]): a list of allowed origins for CORS
        allow_credentials (bool): whether to allow credentials for CORS
        allow_methods (list[str]): a list of allowed HTTP methods for CORS
        allow_headers (list[str]): a list of allowed HTTP headers for CORS
        log_level(str): set log level whose value among [CRITICAL, ERROR,
            WARNING, INFO, DEBUG]
        api_keys (list[str] | str | None): Optional list of API keys. Accepts
            string type as a single api_key. Default to None, which means no
            api key applied.
        ssl (bool): Enable SSL. Requires OS Environment variables
            'SSL_KEYFILE' and 'SSL_CERTFILE'.
        proxy_url (str): The proxy url to register the api_server.
        max_log_len (int): Max number of prompt characters or prompt tokens
            being printed in log. Default: Unlimited
        max_concurrent_requests: This refers to the number of concurrent
            requests that the server can handle. The server is designed to
            process the engine's tasks once the maximum number of concurrent
            requests is reached, regardless of any additional requests sent by
            clients concurrently during that time. Default to None.
        reasoning_parser (str): The reasoning parser name.
        tool_call_parser (str): The tool call parser name.
        allow_terminate_by_client (bool): Allow request from client to terminate server.
        allowed_media_domains (list[str] | None): Optional exact hostname
            allowlist for HTTP(S) media URLs.
        task (str | None): Set to ``'intern-decision'`` to enable decision scoring
            on the PyTorch backend.
        decision_temperature (float | None): Explicit decision calibration,
            overriding checkpoint metadata and known model-path temperatures.
            Must be finite and positive. Unknown models without calibration fail startup.
        management_api_mode (str): ``auto`` keeps management endpoints on the
            main port behind the loopback/bearer gate; ``separate-port`` moves
            them to a dedicated listener; ``off`` does not mount them (404).
        management_key (str | list[str] | None): Bearer tokens for management
            endpoints, required for non-loopback clients in addition to
            ``api_keys``. Accepts a comma-separated string or a list.
        management_api_host (str): Bind host of the management listener
            (``separate-port`` mode only). Loopback default keeps same-host
            RL clients working out of the box.
        management_api_port (int): Port of the management listener; required
            for ``separate-port`` mode and must differ from the other ports.
        allow_insecure_management (bool): Restore legacy behavior where
            remote clients may reach management endpoints unauthenticated.
    """
    if os.getenv('TM_LOG_LEVEL') is None:
        os.environ['TM_LOG_LEVEL'] = log_level
    logger.setLevel(log_level)

    if monitoring_port is not None:
        if not 1 <= monitoring_port <= 65535:
            raise ValueError('monitoring_port must be between 1 and 65535')
        if monitoring_port == server_port:
            raise ValueError('monitoring_port must differ from server_port')
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    management_key = _normalize_keys(management_key)
    # Fail before any engine/download work so misconfiguration is cheap to spot.
    validate_management_options(server_port=server_port,
                                monitoring_port=monitoring_port,
                                management_api_mode=management_api_mode,
                                management_api_port=management_api_port)

    if task not in (None, 'intern-decision'):
        raise ValueError(f'Unknown task: {task!r}. Use task="intern-decision".')
    if decision_temperature is not None:
        if task != 'intern-decision':
            raise ValueError('decision_temperature requires task="intern-decision".')
        from lmdeploy.intern_decision_encoding import resolve_temperature
        decision_temperature = resolve_temperature(model_path, temperature=decision_temperature)
    original_model_path = model_path

    if task is not None:
        from lmdeploy.intern_decision_encoding import resolve_temperature
        from lmdeploy.serve.parsers.decision_parser import validate_decision_config
        if backend_config is None:
            backend_config = PytorchEngineConfig()
        validate_decision_config(backend_config, speculative_config)
        backend_config = replace(backend_config, hf_overrides={
            **(backend_config.hf_overrides or {}), '_lmdeploy_task': 'intern-decision',
        })
        # Input scoring is PyTorch-only; like the CLI, the task selects that backend.
        backend = 'pytorch'
        if not os.path.exists(model_path):
            # Load weights and calibration metadata from the same resolved checkpoint.
            model_name = model_name if model_name is not None else model_path
            model_path = get_model(model_path, backend_config.download_dir, backend_config.revision)
        decision_temperature = resolve_temperature(
            model_path, temperature=decision_temperature, original_model_path=original_model_path)

    server_context = ServerContext()
    server_context.allow_terminate_by_client = allow_terminate_by_client
    server_context.enable_abort_handling = enable_abort_handling
    from lmdeploy.serve.parsers import validate_parser_names
    # Only DeepSeek supports the model-dependent 'default' tool parser.
    if tool_call_parser == 'default':
        # Resolve config only. get_model_arch accepts local checkpoints and HF IDs.
        try:
            arch, _ = get_model_arch(model_path, trust_remote_code=trust_remote_code)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f'Cannot resolve the default tool parser for {model_path!r}: {exc}') from exc
        tool_call_parser = _DEEPSEEK_PARSERS.get(arch, tool_call_parser)
    reasoning_parser, tool_call_parser = validate_parser_names(reasoning_parser, tool_call_parser)

    server_context.default_gen_config = resolve_default_gen_config(
        generation_config,
        model_path,
        trust_remote_code,
    )

    ssl_keyfile, ssl_certfile, http_or_https = None, None, 'http'
    if ssl:
        ssl_keyfile = os.environ['SSL_KEYFILE']
        ssl_certfile = os.environ['SSL_CERTFILE']
        http_or_https = 'https'

    handle_torchrun()
    _, pipeline_class = get_task(backend,
                                 model_path,
                                 trust_remote_code=trust_remote_code,
                                 backend_config=backend_config)
    if isinstance(backend_config, PytorchEngineConfig):
        backend_config.enable_mp_engine = True
        # router replay
        if backend_config.enable_return_routed_experts:
            backend_config.enable_transfer_obj_ref = True
    from lmdeploy.serve.observability.request_trace import supported_engine
    from lmdeploy.trace import ENABLED as TRACE_ENABLED

    trace_enabled = TRACE_ENABLED and supported_engine(backend, backend_config)

    server_context.async_engine = pipeline_class(
        model_path=model_path,
        model_name=model_name,
        backend=backend,
        backend_config=backend_config,
        chat_template_config=chat_template_config,
        max_log_len=max_log_len,
        trust_remote_code=trust_remote_code,
        speculative_config=speculative_config,
        allowed_media_domains=allowed_media_domains,
        enable_request_trace=trace_enabled,
        **kwargs)
    set_parsers(server_context, reasoning_parser, tool_call_parser)
    if task is not None:
        from lmdeploy.serve.parsers.decision_parser import create_decision_context
        try:
            server_context.decision_context = create_decision_context(
                server_context.async_engine, model_path, temperature=decision_temperature,
                original_model_path=original_model_path)
        except BaseException:
            server_context.async_engine.close()
            raise

    server_context.api_keys = api_keys

    # create FastAPI lifespan events
    lifespan = create_lifespan_handler(backend_config,
                                       server_context.async_engine,
                                       server_context,
                                       monitoring_config=(dict(host=server_name,
                                                               port=monitoring_port,
                                                               api_keys=api_keys,
                                                               ssl_keyfile=ssl_keyfile,
                                                               ssl_certfile=ssl_certfile)
                                                          if monitoring_port is not None else None),
                                       management_config=(dict(management_keys=management_key,
                                                               api_keys=api_keys,
                                                               allow_insecure_management=allow_insecure_management,
                                                               host=management_api_host,
                                                               port=management_api_port,
                                                               ssl_keyfile=ssl_keyfile,
                                                               ssl_certfile=ssl_certfile)
                                                          if management_api_mode == 'separate-port' else None))

    app_class = _TracingFastAPI if trace_enabled else FastAPI
    if disable_fastapi_docs:
        app = app_class(docs_url=None,
                        redoc_url=None,
                        openapi_url=None,
                        lifespan=lifespan)
    else:
        app = app_class(docs_url='/', lifespan=lifespan)

    from lmdeploy.serve.observability.request_trace import HEADER

    router = create_openai_router(server_context, management_api_mode)
    app.include_router(router)
    app.include_router(create_anthropic_router(server_context))
    app.include_router(create_responses_router(server_context))
    app.add_exception_handler(RequestValidationError,
                              validation_exception_handler)
    mount_metrics(app, backend_config is not None and backend_config.enable_metrics)

    if allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allow_origins,
            expose_headers=[HEADER] if trace_enabled else [],
            allow_credentials=allow_credentials,
            allow_methods=allow_methods,
            allow_headers=allow_headers,
        )

    if server_context.decision_context is not None:
        app.add_middleware(DecisionOnlyMiddleware)

    if api_keys is not None and (tokens := [key for key in api_keys if key]):
        # Management paths are governed by ManagementGuardMiddleware's union
        # policy; the inference-facing auth middleware must not double-gate
        # them with only --api-keys.
        app.add_middleware(AuthenticationMiddleware,
                           tokens=tokens,
                           skip_predicate=is_management_path)

    def is_engine_sleeping() -> bool:
        eng = server_context.async_engine
        return eng is not None and eng.is_sleeping

    app.add_middleware(EngineSleepingMiddleware,
                       is_sleeping=is_engine_sleeping)

    # set the maximum number of concurrent requests
    if max_concurrent_requests is not None:
        app.add_middleware(ConcurrencyLimitMiddleware,
                           max_concurrent_requests=max_concurrent_requests)

    if management_api_mode != 'off':
        # Added last so the gate sits outermost: management requests are
        # audited and gated before concurrency limits or engine availability
        # middlewares see them.
        app.add_middleware(ManagementGuardMiddleware,
                           tokens=[*(management_key or []), *(api_keys or [])],
                           allow_insecure_management=allow_insecure_management)
    warn_management_exposure(server_name=server_name,
                             management_api_mode=management_api_mode,
                             management_api_host=management_api_host,
                             has_keys=bool(management_key or api_keys),
                             allow_insecure_management=allow_insecure_management)

    if proxy_url is not None:
        server_context.proxy_url = proxy_url
        server_context.api_server_url = f'{http_or_https}://{server_name}:{server_port}'  # noqa
    configure_uvicorn_logging()
    config = uvicorn.Config(app=app,
                            log_config=None,
                            host=server_name,
                            port=server_port,
                            log_level=os.getenv('UVICORN_LOG_LEVEL', 'info').lower(),
                            ssl_keyfile=ssl_keyfile,
                            ssl_certfile=ssl_certfile,
                            timeout_keep_alive=int(
                                os.environ.get('UVICORN_TIMEOUT_KEEP_ALIVE', 5)))
    if config.workers > 1:
        logger.error('Multiple Uvicorn workers are not supported. Set WEB_CONCURRENCY=1 and use --dp for replicas.')
        server_context.async_engine.close()
        raise SystemExit(3)
    # Keep the startup hint visible with LMDeploy's default ERROR level, using
    # the same asynchronous sink and log level as Uvicorn's other startup messages.
    logging.getLogger('uvicorn.error').info(
        'Please open %s://%s:%s in a browser for detailed API usage.',
        http_or_https, server_name, server_port)
    server = APIServer(config, draining=server_context.draining)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    # Preserve uvicorn.run's non-zero exit status on failed startup.
    if not server.started:
        raise SystemExit(3)


if __name__ == '__main__':
    import fire

    fire.Fire(serve)
