# Copyright (c) OpenMMLab. All rights reserved.
# adapted from https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/server_utils.py
import hashlib
import secrets
from collections.abc import Awaitable, Callable
from http import HTTPStatus

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import URL, Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

# Raw peer addresses are numeric; 'localhost' never appears in scope['client'].
_LOOPBACK_HOSTS = frozenset({'127.0.0.1', '::1'})

MANAGEMENT_ENDPOINTS = frozenset({
    '/terminate',
    '/sleep',
    '/wakeup',
    '/is_sleeping',
    '/abort_request',
    '/update_weights',
    '/update_weights_from_ipc',
    '/update_weights_from_distributed',
    '/init_weights_update_group',
    '/destroy_weights_update_group',
})
MANAGEMENT_PATH_PREFIXES = ('/distserve',)

MANAGEMENT_UNAUTHENTICATED_BODY = {
    'error': 'management endpoint requires authentication for non-loopback clients',
    'remediation': [
        "add --management-key <key> and send 'Authorization: Bearer <key>'",
        'or start with --allow-insecure-management to restore legacy behavior',
        'or use --management-api-mode=separate-port for hard isolation',
    ],
}


def is_management_path(path: str) -> bool:
    """Whether an HTTP path belongs to the management plane."""
    return path in MANAGEMENT_ENDPOINTS or path.startswith(MANAGEMENT_PATH_PREFIXES)


def protocol_error_response(path: str, error: RequestError) -> JSONResponse:
    """Render shared middleware errors in the route's native protocol."""
    if path.startswith('/v1/messages'):
        from lmdeploy.serve.anthropic.errors import create_request_error_response
        return create_request_error_response(error)
    if path.startswith('/v1/responses'):
        from lmdeploy.serve.openai.responses.request import request_error_response
        return request_error_response(error)
    from lmdeploy.serve.openai.errors import create_request_error_response
    return create_request_error_response(error)


def validate_json_request(raw_request: Request):
    content_type = raw_request.headers.get('content-type', '').lower()
    media_type = content_type.split(';', maxsplit=1)[0]
    if media_type != 'application/json':
        raise RequestValidationError(errors=["Unsupported Media Type: Only 'application/json' is allowed"])


class DecisionOnlyMiddleware:
    """Reject other engine tasks on a decision-only server."""

    UNSUPPORTED_ROUTES = frozenset({
        '/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
        '/generate', '/pooling', '/get_ppl',
    })

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if scope['type'] == 'http' and scope['method'] == 'POST':
            path = scope['path'].removeprefix(scope.get('root_path', '')).rstrip('/')
            if path in self.UNSUPPORTED_ROUTES:
                response = protocol_error_response(path, RequestError(
                    ErrorCode.UNSUPPORTED_FEATURE,
                    'This server uses --task intern-decision and only supports decision inference. '
                    'Use POST /v1/decisions or POST /v1/systemone; run other inference on a separate server.',
                ))
                return response(scope, receive, send)
        return self.app(scope, receive, send)


class EngineSleepingMiddleware:
    """Pure ASGI middleware that returns 503 for configured inference routes
    when ``is_sleeping()`` is true (after ``POST /sleep``, until ``POST
    /wakeup``).

    Notes
    -----
    - Skips non-http scopes (except ``http``/``websocket`` are passed through
      to the app; only ``http`` requests are gated).
    - HTTP ``OPTIONS`` is passed through so CORS preflight is unaffected.
    """

    # POST routes rejected while sleeping (see POST /sleep, /wakeup).
    DEFAULT_PROTECTED_INFERENCE_ROUTES = frozenset({
        ('POST', '/v1/chat/completions'),
        ('POST', '/v1/completions'),
        ('POST', '/v1/responses'),
        ('POST', '/v1/messages'),
        ('POST', '/v1/decisions'),
        ('POST', '/v1/systemone'),
        ('POST', '/generate'),
    })

    def __init__(
        self,
        app: ASGIApp,
        is_sleeping: Callable[[], bool],
        protected_routes: frozenset[tuple[str, str]] | None = None,
    ) -> None:
        self.app = app
        self.is_sleeping = is_sleeping
        self.protected_routes = protected_routes or type(self).DEFAULT_PROTECTED_INFERENCE_ROUTES

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if scope['type'] not in ('http', 'websocket'):
            return self.app(scope, receive, send)
        if scope['type'] == 'http' and scope['method'] == 'OPTIONS':
            return self.app(scope, receive, send)
        if scope['type'] == 'http':
            root_path = scope.get('root_path', '')
            url_path = URL(scope=scope).path.removeprefix(root_path)
            key = (scope['method'], url_path)
            if key in self.protected_routes and self.is_sleeping():
                response = protocol_error_response(
                    url_path,
                    RequestError(
                        ErrorCode.ENGINE_UNAVAILABLE,
                        'Engine is sleeping; call POST /wakeup before inference '
                        '(e.g. tags=weights&tags=kv_cache).',
                    ),
                )
                return response(scope, receive, send)
        return self.app(scope, receive, send)


class BearerVerifier:
    """Constant-time check that a request carries one of the accepted Bearer
    tokens."""

    def __init__(self, tokens: list[str]) -> None:
        self.api_tokens = [hashlib.sha256(t.encode('utf-8')).digest() for t in tokens]

    def verify(self, headers: Headers) -> bool:
        authorization_header_value = headers.get('Authorization')
        if not authorization_header_value:
            return False

        scheme, _, param = authorization_header_value.partition(' ')
        if scheme.lower() != 'bearer':
            return False

        param_hash = hashlib.sha256(param.encode('utf-8')).digest()

        token_match = False
        for token_hash in self.api_tokens:
            token_match |= secrets.compare_digest(param_hash, token_hash)

        return token_match


class AuthenticationMiddleware:
    """Pure ASGI middleware that authenticates each request by checking if the
    Authorization Bearer token exists and equals anyof "{api_key}".

    Notes
    -----
    There are two cases in which authentication is skipped:
        1. The HTTP method is OPTIONS.
        2. The request path doesn't start with /v1 (e.g. /health).
    """

    def __init__(self,
                 app: ASGIApp,
                 tokens: list[str],
                 skip_predicate: Callable[[str], bool] | None = None) -> None:
        self.app = app
        self.verifier = BearerVerifier(tokens)
        # Path prefixes that bypass authentication
        self.skip_prefixes = [
            '/health',  # Health check endpoints
            '/docs',  # Swagger UI documentation
            '/redoc',  # ReDoc documentation
        ]
        # Extra per-path bypass, e.g. management endpoints gated by
        # ManagementGuardMiddleware with its own (union) token policy.
        self.skip_predicate = skip_predicate

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if scope['type'] not in ('http', 'websocket'):
            # scope["type"] can be "lifespan" or "startup" for example,
            # in which case we don't need to do anything
            return self.app(scope, receive, send)
        if scope['type'] == 'http' and scope['method'] == 'OPTIONS':
            return self.app(scope, receive, send)

        root_path = scope.get('root_path', '')
        url_path = URL(scope=scope).path.removeprefix(root_path)
        headers = Headers(scope=scope)
        if not any(url_path.startswith(path) for path in self.skip_prefixes) \
                and not (self.skip_predicate and self.skip_predicate(url_path)) \
                and not self.verifier.verify(headers):
            response = protocol_error_response(
                url_path, RequestError(ErrorCode.UNAUTHORIZED))
            return response(scope, receive, send)
        return self.app(scope, receive, send)


class ManagementGuardMiddleware:
    """Audit and gate every management-plane request.

    Gate matrix, evaluated in order for each management request:

    1. Loopback source (same-host RL clients such as checkpoint-engine and
       XTuner) -> allowed.
    2. Valid Bearer token (--management-key or --api-keys) -> allowed.
    3. ``allow_insecure_management`` set -> allowed, with a WARNING per request.
    4. Otherwise -> 403 with a self-explanatory remediation body.

    ``tokens`` is the union of management and inference API keys; both are
    accepted on management endpoints.
    """

    def __init__(self,
                 app: ASGIApp,
                 tokens: list[str] | None = None,
                 allow_insecure_management: bool = False) -> None:
        self.app = app
        self.verifier = BearerVerifier([token for token in (tokens or []) if token])
        self.allow_insecure_management = allow_insecure_management

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if scope['type'] != 'http' or scope['method'] == 'OPTIONS':
            return self.app(scope, receive, send)
        root_path = scope.get('root_path', '')
        url_path = URL(scope=scope).path.removeprefix(root_path)
        if not is_management_path(url_path):
            return self.app(scope, receive, send)
        client = scope.get('client')
        client_host = client[0] if client else ''
        # Audit log: one INFO line per management request, allowed or not.
        logger.info('management %s %s from %s', scope['method'], url_path,
                    client_host or 'unknown')
        if client_host in _LOOPBACK_HOSTS:
            return self.app(scope, receive, send)
        if self.verifier.verify(Headers(scope=scope)):
            return self.app(scope, receive, send)
        if self.allow_insecure_management:
            logger.warning(
                'Unauthenticated management request %s %s from %s is allowed by '
                '--allow-insecure-management.', scope['method'], url_path,
                client_host or 'unknown')
            return self.app(scope, receive, send)
        response = JSONResponse(MANAGEMENT_UNAUTHENTICATED_BODY,
                                status_code=HTTPStatus.FORBIDDEN)
        return response(scope, receive, send)
