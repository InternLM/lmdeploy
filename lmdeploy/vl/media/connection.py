# Copyright (c) OpenMMLab. All rights reserved.
import ipaddress
import os
import re
import socket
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


def _read_http_body(response, max_download_bytes: int) -> bytes:
    # Older urllib3 versions can inflate a compressed chunk without a bound.
    # Require identity encoding to keep each decoded chunk bounded.
    if response.headers.get('Content-Encoding', 'identity').strip().lower() not in ('', 'identity'):
        raise ValueError('Bounded media downloads require identity Content-Encoding.')
    if 'Transfer-Encoding' not in response.headers:
        try:
            content_length = int(response.headers.get('Content-Length', '0'))
        except ValueError:
            content_length = 0
        if content_length > max_download_bytes:
            raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
    data = bytearray()
    for chunk in response.iter_content(chunk_size=65536):
        if len(data) + len(chunk) > max_download_bytes:
            raise ValueError(f'Media download exceeds the {max_download_bytes}-byte limit.')
        data.extend(chunk)
    return bytes(data)


def _load_http_url(url_spec: ParseResult, media_io: MediaIO[_M],
                   allowed_media_domains: list[str] | None = None, *, max_download_bytes: int | None = None) -> _M:
    if max_download_bytes is not None and (isinstance(max_download_bytes, bool)
                                           or not isinstance(max_download_bytes, int) or max_download_bytes < 0):
        raise ValueError('max_download_bytes must be a non-negative integer or None.')
    url = url_spec.geturl()
    allowed_media_domains = {domain.lower() for domain in allowed_media_domains} if allowed_media_domains else None
    fetch_timeout = 10
    if isinstance(media_io, ImageMediaIO):
        fetch_timeout = int(os.environ.get('LMDEPLOY_IMAGE_FETCH_TIMEOUT', 10))
    elif isinstance(media_io, VideoMediaIO):
        fetch_timeout = int(os.environ.get('LMDEPLOY_VIDEO_FETCH_TIMEOUT', 30))

    request_headers, request_options = headers, {}
    if max_download_bytes is not None:
        request_headers = {**headers, 'Accept-Encoding': 'identity'}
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
                data = response.content if max_download_bytes is None else _read_http_body(response, max_download_bytes)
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
    media_parts = data_spec.split(';')
    if len(media_parts) < 2:
        raise ValueError(f'Invalid data URL: data:{url_spec_path}')
    media_type, data_type = media_parts[0], media_parts[-1]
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

    An optional HTTP byte budget stops oversized downloads before decoding and requires identity Content-Encoding. Other
    callers retain unlimited downloads. Data, file, and Petrel URLs remain subject to the media IO's own limits.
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
