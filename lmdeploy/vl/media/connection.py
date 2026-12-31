# Copyright (c) OpenMMLab. All rights reserved.
import ipaddress
import os
import re
import socket
import zlib
from pathlib import Path
from typing import TypeVar
from urllib.parse import ParseResult, urljoin, urlparse
from urllib.request import url2pathname

import requests
from urllib3.util import parse_url

from .base import MediaInputError, MediaIO
from .image import ImageMediaIO
from .video import VideoMediaIO

_M = TypeVar('_M')
_PETREL_URL_RE = re.compile(r'^(?:[A-Za-z0-9._-]+:)?s3://')

DEFAULT_MEDIA_MAX_BYTES = 64 * 1024**2
DEFAULT_VIDEO_MAX_BYTES = 256 * 1024**2

headers = {
    'User-Agent':
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'
}


def _is_safe_url(url: str) -> tuple[bool, str]:
    """Check if the URL is safe to fetch (not internal/private)."""
    try:
        parsed = parse_url(url)
        if parsed.scheme not in ('http', 'https'):
            return False, f'Unsupported scheme: {parsed.scheme}'

        hostname = parsed.hostname
        if not hostname:
            return False, 'Could not parse hostname from URL'
        if hostname.startswith('[') and hostname.endswith(']'):
            hostname = hostname[1:-1]

        # check all IPs (IPv4 + IPv6) using getaddrinfo
        try:
            infos = socket.getaddrinfo(hostname, None)
        except socket.gaierror:
            return False, 'Hostname resolution failed'

        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            # block any IP that is not globally routable (covers private, loopback,
            # link-local, multicast, reserved, unspecified, etc.)
            if not ip.is_global:
                return False, f'Blocked non-global IP detected: {ip}'

        return True, 'URL is safe'
    except Exception as e:
        return False, f'URL validation failed: {str(e)}'


def _close_redirect_body(response, **kwargs):
    # Session.send prepares response.next even with allow_redirects=False and
    # consumes redirect bodies in the process. Close before it can do so.
    if response.is_redirect:
        response.close()
    return response


def _validate_non_negative_int(value: object, error_message: str) -> int:
    """Validate that a byte budget is a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(error_message)
    return value


def _read_env_max_bytes(env_name: str) -> int | None:
    """Parse an optional non-negative byte limit from an environment
    variable."""
    raw = os.environ.get(env_name)
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        parsed = int(stripped, 10)
    except ValueError as exc:
        raise ValueError(f'{env_name} must be a non-negative integer.') from exc
    if parsed < 0:
        raise ValueError(f'{env_name} must be a non-negative integer.')
    return parsed


def _resolve_download_budget(media_io: MediaIO[_M], max_download_bytes: int | None) -> tuple[int, bool]:
    """Resolve the effective HTTP byte budget and encoding policy."""
    if max_download_bytes is not None:
        return _validate_non_negative_int(
            max_download_bytes, 'max_download_bytes must be a non-negative integer or None.'), True

    server_budget = None
    if isinstance(media_io, ImageMediaIO):
        server_budget = _read_env_max_bytes('LMDEPLOY_IMAGE_MAX_BYTES')
    elif isinstance(media_io, VideoMediaIO):
        server_budget = _read_env_max_bytes('LMDEPLOY_VIDEO_MAX_BYTES')
    if server_budget is None:
        server_budget = _read_env_max_bytes('LMDEPLOY_MEDIA_MAX_BYTES')
    if server_budget is None:
        server_budget = DEFAULT_VIDEO_MAX_BYTES if isinstance(media_io, VideoMediaIO) else DEFAULT_MEDIA_MAX_BYTES

    media_kwargs = getattr(media_io, 'kwargs', None)
    if isinstance(media_kwargs, dict) and media_kwargs.get('max_download_bytes') is not None:
        req_budget = _validate_non_negative_int(
            media_kwargs['max_download_bytes'], 'max_download_bytes must be a non-negative integer or None.')
        server_budget = min(server_budget, req_budget)
    return server_budget, False


def _decompress_http_body(response, max_download_bytes: int, encoding: str) -> bytes:
    """Stream and decompress a gzip or deflate HTTP response within a byte
    budget."""
    raw_obj = getattr(response, 'raw', None)
    if raw_obj is None or not hasattr(raw_obj, 'stream'):
        data = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            if len(data) + len(chunk) > max_download_bytes:
                raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
            data.extend(chunk)
        return bytes(data)

    data = bytearray()
    raw_bytes = 0
    wire_limit = max_download_bytes + 65536
    wbits = (16 + zlib.MAX_WBITS) if encoding in ('gzip', 'x-gzip') else zlib.MAX_WBITS
    decompressor = zlib.decompressobj(wbits)
    started = False

    for chunk in raw_obj.stream(65536, decode_content=False):
        if not chunk:
            continue
        raw_bytes += len(chunk)
        if raw_bytes > wire_limit:
            raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
        pending = chunk
        while pending:
            try:
                out = decompressor.decompress(pending, max_download_bytes + 1 - len(data))
                started = True
            except zlib.error as exc:
                if encoding == 'deflate' and not started:
                    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                    started = True
                    continue
                raise ValueError('Invalid compressed media payload.') from exc
            if len(data) + len(out) > max_download_bytes:
                raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
            data.extend(out)
            if decompressor.unconsumed_tail:
                pending = decompressor.unconsumed_tail
            elif decompressor.eof and decompressor.unused_data:
                if encoding in ('gzip', 'x-gzip'):
                    pending = decompressor.unused_data
                    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    raise ValueError('Invalid compressed media payload.')
            else:
                pending = b''

    try:
        tail = decompressor.flush()
    except zlib.error as exc:
        raise ValueError('Invalid compressed media payload.') from exc
    if len(data) + len(tail) > max_download_bytes:
        raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
    data.extend(tail)
    if encoding in ('gzip', 'x-gzip') and raw_bytes > 0 and not decompressor.eof:
        raise ValueError('Incomplete gzip media payload.')
    return bytes(data)


def _read_http_body(response, max_download_bytes: int, *, strict_identity: bool = True) -> bytes:
    raw_encoding = response.headers.get('Content-Encoding', 'identity')
    encoding = (raw_encoding.strip().lower() or 'identity') if isinstance(raw_encoding, str) else 'identity'
    if strict_identity:
        # Older urllib3 versions can inflate a compressed chunk without a bound.
        # Explicit caller budgets require identity encoding.
        if encoding != 'identity':
            raise ValueError('Bounded media downloads require identity Content-Encoding.')
    elif encoding not in ('identity', 'gzip', 'x-gzip', 'deflate'):
        raise ValueError(f'Unsupported Content-Encoding for bounded media download: {encoding}')

    if 'Transfer-Encoding' not in response.headers:
        try:
            content_length = int(response.headers.get('Content-Length', '0'))
        except (ValueError, TypeError):
            content_length = 0
        wire_limit = max_download_bytes if encoding == 'identity' else max_download_bytes + 65536
        if content_length > wire_limit:
            raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')

    if (not isinstance(response, requests.Response)
            and 'iter_content' not in vars(response)
            and isinstance(getattr(response, 'content', None), (bytes, bytearray))):
        raw_content = bytes(response.content)
        if len(raw_content) > max_download_bytes:
            raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
        return raw_content

    if encoding != 'identity':
        return _decompress_http_body(response, max_download_bytes, encoding)

    data = bytearray()
    for chunk in response.iter_content(chunk_size=65536):
        if len(data) + len(chunk) > max_download_bytes:
            raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
        data.extend(chunk)
    return bytes(data)


def _load_http_url(url_spec: ParseResult, media_io: MediaIO[_M],
                   allowed_media_domains: list[str] | None = None, *, max_download_bytes: int | None = None) -> _M:
    budget, strict_identity = _resolve_download_budget(media_io, max_download_bytes)
    url = url_spec.geturl()
    allowed_media_domains = {domain.lower() for domain in allowed_media_domains} if allowed_media_domains else None
    fetch_timeout = 10
    if isinstance(media_io, ImageMediaIO):
        fetch_timeout = int(os.environ.get('LMDEPLOY_IMAGE_FETCH_TIMEOUT', 10))
    elif isinstance(media_io, VideoMediaIO):
        fetch_timeout = int(os.environ.get('LMDEPLOY_VIDEO_FETCH_TIMEOUT', 30))

    request_headers = {**headers, 'Accept-Encoding': 'identity'} if strict_identity else headers
    request_options = {'stream': True, 'hooks': {'response': _close_redirect_body}}
    max_redirects = 3
    with requests.Session() as client:
        for _ in range(max_redirects + 1):
            parsed = parse_url(url)
            if parsed.scheme not in ('http', 'https'):
                raise ValueError(f'URL is blocked for security reasons: Unsupported scheme: {parsed.scheme}')
            if not parsed.hostname:
                raise ValueError('URL is blocked for security reasons: Could not parse hostname from URL')
            if allowed_media_domains and parsed.hostname not in allowed_media_domains:
                raise ValueError('The URL must be from one of the allowed domains: '
                                 f'{allowed_media_domains}. Input URL domain: {parsed.hostname}')

            is_safe, reason = _is_safe_url(parsed.url)
            if not is_safe:
                raise ValueError(f'URL is blocked for security reasons: {reason}')

            response = client.get(parsed.url, headers=request_headers, timeout=fetch_timeout,
                                  allow_redirects=False, **request_options)
            try:
                if response.is_redirect:
                    location = response.headers.get('Location')
                    if not location:
                        raise ValueError('Redirect response missing Location header')
                    url = urljoin(parsed.url, location)
                    continue

                response.raise_for_status()
                data = _read_http_body(response, budget, strict_identity=strict_identity)
                return media_io.load_bytes(data)
            finally:
                response.close()

    raise ValueError('Exceeded maximum media URL redirects')


def _load_data_url(url_spec: ParseResult, media_io: MediaIO[_M]) -> _M:
    url_spec_path = url_spec.path or ''
    parts = url_spec_path.split(',', 1)
    if len(parts) != 2 or not parts[1]:
        raise ValueError(f'Invalid data URL: data:{url_spec_path}')
    data_spec, data = parts
    media_parts = data_spec.split(';', 1)
    if len(media_parts) != 2:
        raise ValueError(f'Invalid data URL: data:{url_spec_path}')
    media_type, data_type = media_parts
    # media_type starts with a leading "/" (e.g., "/video/jpeg")
    media_type = media_type.lstrip('/')

    if data_type != 'base64':
        msg = 'Only base64 data URLs are supported for now.'
        raise NotImplementedError(msg)

    return media_io.load_base64(media_type, data)


def _load_file_url(url_spec: ParseResult, media_io: MediaIO[_M]) -> _M:
    url_spec_path = url_spec.path or ''
    url_spec_netloc = url_spec.netloc or ''
    filepath = Path(url2pathname(url_spec_netloc + url_spec_path))
    try:
        return media_io.load_file(filepath)
    except OSError as exc:
        # This is the only place a user-supplied path is opened directly, so an
        # OSError escaping media_io.load_file is attributable to the user's
        # file. Wrap it with a message built from the resolved path and the
        # errno text only: str(exc) may also name server-internal files (some
        # backends stage the bytes through a NamedTemporaryFile before
        # decoding), which must stay private to the server log.
        raise MediaInputError(f'Failed to read media file {filepath}: {exc.strerror or exc}') from exc


def load_from_url(url: str, media_io: MediaIO[_M], allowed_media_domains: list[str] | None = None, *,
                  max_download_bytes: int | None = None) -> _M:
    """Load media from a HTTP, data, file, or Petrel object-storage url.

    Petrel URLs use the ``[cluster:]s3://bucket/key`` form; the optional ``petrel_client`` package reads them using the
    configuration file named by ``PETREL_CONF_PATH``. The cluster prefix is optional and resolved by the client's
    configured default, so no particular cluster name is assumed here.

    HTTP(S) downloads stream with a default byte budget (configurable via ``LMDEPLOY_MEDIA_MAX_BYTES``,
    ``LMDEPLOY_IMAGE_MAX_BYTES``, and ``LMDEPLOY_VIDEO_MAX_BYTES``) to stop oversized payloads before decoding. Explicit
    ``max_download_bytes`` budgets additionally require identity ``Content-Encoding``. Data, file, and Petrel URLs
    remain subject to the media IO's own limits.
    """
    if _PETREL_URL_RE.match(url):
        conf_path = os.environ.get('PETREL_CONF_PATH')
        if not conf_path:
            raise ValueError('PETREL_CONF_PATH is required for Petrel s3 URLs')
        try:
            from petrel_client.client import Client
        except ImportError as exc:
            raise RuntimeError('petrel_client is required for Petrel s3 URLs') from exc
        client = getattr(load_from_url, '_petrel_client', None)
        client_conf = getattr(load_from_url, '_petrel_conf', None)
        if client is None or client_conf != conf_path:
            client = Client(conf_path=conf_path)
            load_from_url._petrel_client = client
            load_from_url._petrel_conf = conf_path
        return media_io.load_bytes(client.get(url))

    url_spec = urlparse(url)

    if url_spec.scheme and url_spec.scheme.startswith('http'):
        return _load_http_url(url_spec, media_io, allowed_media_domains, max_download_bytes=max_download_bytes)

    if url_spec.scheme == 'data':
        return _load_data_url(url_spec, media_io)

    # file url or raw file path (absolute or relative)
    if url_spec.scheme == 'file' or os.path.exists(url) or os.path.exists(url_spec.path):
        return _load_file_url(url_spec, media_io)

    msg = 'The URL must be either a HTTP, data or file URL.'
    raise ValueError(msg)
