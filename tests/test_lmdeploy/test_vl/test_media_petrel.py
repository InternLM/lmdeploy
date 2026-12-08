# Copyright (c) OpenMMLab. All rights reserved.
"""Load Petrel object-storage URLs through the optional petrel_client."""
import sys
import types
from unittest.mock import Mock

import pytest

from lmdeploy.vl.media import connection


def _clear_petrel_cache():
    for attr in ('_petrel_client', '_petrel_conf'):
        if hasattr(connection.load_from_url, attr):
            delattr(connection.load_from_url, attr)


@pytest.fixture
def petrel_client(monkeypatch):
    created = []

    class FakeClient:

        def __init__(self, conf_path):
            created.append(conf_path)

        def get(self, url):
            return b'petrel-bytes'

    package = types.ModuleType('petrel_client')
    module = types.ModuleType('petrel_client.client')
    module.Client = FakeClient
    package.client = module
    monkeypatch.setitem(sys.modules, 'petrel_client', package)
    monkeypatch.setitem(sys.modules, 'petrel_client.client', module)
    monkeypatch.setenv('PETREL_CONF_PATH', '/tmp/petrel.conf')
    _clear_petrel_cache()
    yield created
    _clear_petrel_cache()


@pytest.mark.parametrize('url', [
    's3://bucket/key.jpg',
    'h_cluster:s3://bucket/key.jpg',
    'another_cluster:s3://bucket/key.jpg',
])
def test_petrel_urls_use_the_configured_client(url, petrel_client):
    media_io = Mock()
    assert connection.load_from_url(url, media_io) is media_io.load_bytes.return_value
    media_io.load_bytes.assert_called_once_with(b'petrel-bytes')
    assert petrel_client == ['/tmp/petrel.conf']


def test_petrel_client_is_reused_across_urls(petrel_client):
    media_io = Mock()
    connection.load_from_url('s3://bucket/a.jpg', media_io)
    connection.load_from_url('h_cluster:s3://bucket/b.jpg', media_io)
    assert petrel_client == ['/tmp/petrel.conf']
    assert media_io.load_bytes.call_count == 2


def test_petrel_conf_path_is_required(monkeypatch):
    _clear_petrel_cache()
    monkeypatch.delenv('PETREL_CONF_PATH', raising=False)
    with pytest.raises(ValueError, match='PETREL_CONF_PATH'):
        connection.load_from_url('s3://bucket/key.jpg', Mock())


def test_petrel_client_is_required(monkeypatch):
    _clear_petrel_cache()
    monkeypatch.setenv('PETREL_CONF_PATH', '/tmp/petrel.conf')
    monkeypatch.setitem(sys.modules, 'petrel_client', None)
    monkeypatch.setitem(sys.modules, 'petrel_client.client', None)
    with pytest.raises(RuntimeError, match='petrel_client'):
        connection.load_from_url('s3://bucket/key.jpg', Mock())
