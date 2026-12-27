# Copyright (c) OpenMMLab. All rights reserved.
"""Run:ai 0.17 S3 metadata and tensor selection tests."""
import inspect
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import pytest
import torch
from safetensors.torch import load_file, save_file

from lmdeploy.archs import autoget_backend_config
from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.weight_loader.model_weight_loader import ModelWeightLoader
from lmdeploy.utils import (
    _get_runai_metadata_signature,
    configure_runai_streamer,
    get_model,
    get_runai_model_uri,
    get_runai_s3_credentials,
    get_runai_s3_endpoint,
    is_runai_model,
)


def _write_cache_source(model_dir, model_uri):
    marker = {'model_uri': model_uri, 's3_endpoint': get_runai_s3_endpoint()}
    (model_dir / '.lmdeploy_runai_source.json').write_text(json.dumps(marker))


class _Model(torch.nn.Module):

    def __init__(self, draft=False):
        super().__init__()
        self.draft = draft
        self.loaded = {}

    def is_unused_checkpoint_weight(self, name):
        return self.draft and not name.startswith('mtp.')

    def load_weights(self, weights):
        for name, tensor in weights:
            self.loaded[name] = tensor.clone()


def test_runai_s3_metadata_and_selected_weights(tmp_path):
    files = [tmp_path / 'model-00001-of-00002.safetensors', tmp_path / 'subdir/model-00002-of-00002.safetensors']
    files[1].parent.mkdir()
    save_file({'model.x': torch.ones(1024)}, str(files[0]))
    save_file({'mtp.x': torch.arange(4, dtype=torch.float32)}, str(files[1]))
    extra = tmp_path / files[1].name
    save_file({'extra.x': torch.zeros(1)}, str(extra))
    index = {'weight_map': {'model.x': files[0].name, 'mtp.x': 'subdir/' + files[1].name}}

    def pull_metadata(model_uri, dst, allow_pattern=None):
        assert '*.safetensors' not in allow_pattern
        (Path(dst) / 'config.json').write_text('{}')
        (Path(dst) / 'model.safetensors.index.json').write_text(json.dumps(index))

    model_uri = 's3://test-bucket/model'
    pull_mock = Mock(side_effect=pull_metadata)
    fake_runai = SimpleNamespace(pull_files=pull_mock)
    with patch.dict('sys.modules', {'runai_model_streamer': fake_runai}), patch(
            'lmdeploy.utils._get_runai_metadata_signature', return_value='metadata-v1'):
        model_dir = get_model(model_uri, download_dir=str(tmp_path / 'metadata'))
        assert get_model(model_uri, download_dir=str(tmp_path / 'metadata')) == model_dir
        assert pull_mock.call_count == 1
    assert get_runai_model_uri(model_dir) == model_uri
    assert is_runai_model(model_uri)
    assert is_runai_model(model_dir)
    assert not is_runai_model(str(tmp_path))
    remote_files = [model_uri + '/' + files[0].name, model_uri + '/subdir/' + files[1].name]
    remote_extra = model_uri + '/' + extra.name
    local_files = dict(zip(remote_files + [remote_extra], map(str, files + [extra])))

    requested_files = []

    class FakeStreamer:
        total_size = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream_files(self, paths, **kwargs):
            requested_files.append(list(paths))
            self.paths = paths
            self.tensor_names = kwargs['tensor_names']
            assert kwargs['s3_credentials'] is credentials
            assert kwargs['owned'] is True

        def get_tensors(self):
            for path in self.paths:
                for name, tensor in load_file(local_files[path]).items():
                    if self.tensor_names is None or name in self.tensor_names:
                        yield name, tensor

    fake_runai.SafetensorsStreamer = FakeStreamer
    fake_runai.list_safetensors = Mock(side_effect=AssertionError('Indexed models should not list S3 objects'))
    credentials = object()
    with patch.dict('sys.modules', {'runai_model_streamer': fake_runai}), patch(
            'lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_s3_credentials', return_value=credentials):
        draft = _Model(draft=True)
        ModelWeightLoader(model_dir).load_model_weights(draft)
        assert set(draft.loaded) == {'mtp.x'}
        assert draft.loaded['mtp.x'].tolist() == [0, 1, 2, 3]
        assert requested_files[-1] == [remote_files[1]]

        target = _Model()
        ModelWeightLoader(model_dir).load_model_weights(target)
        assert set(target.loaded) == {'model.x', 'mtp.x'}
        assert set(requested_files[-1]) == set(remote_files)

        index['weight_map']['mtp.x'] = '../invalid.safetensors'
        (Path(model_dir) / 'model.safetensors.index.json').write_text(json.dumps(index))
        with pytest.raises(ValueError, match='unsafe shard name'):
            ModelWeightLoader(model_dir).load_model_weights(_Model(draft=True))
        fake_runai.list_safetensors.assert_not_called()


def test_runai_s3_metadata_selects_pytorch_backend(tmp_path):
    model_dir = tmp_path / 'metadata'
    model_dir.mkdir()
    _write_cache_source(model_dir, 's3://test-bucket/model')
    with patch('lmdeploy.turbomind.is_available', return_value=True) as available:
        backend, config = autoget_backend_config(str(model_dir))
    assert backend == 'pytorch'
    assert isinstance(config, PytorchEngineConfig)
    available.assert_not_called()


@pytest.mark.parametrize('suffix', ['weight_scale', 'deq_scale', 'weight'])
def test_runai_modelslim_standard_index(tmp_path, suffix):
    _write_cache_source(tmp_path, 's3://test-bucket/model')
    index = {'weight_map': {'proj.' + suffix: 'shard.safetensors'}}
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(index))
    loader = ModelWeightLoader(str(tmp_path), quant_method='modelslim')
    assert loader._is_sharded == (suffix != 'weight')
    assert loader._runai_weight == ('quant_model_weights.safetensors' if suffix == 'weight' else 'model.safetensors')


@pytest.mark.parametrize('filename', [
    'model.safetensors', 'quant_model_weights.safetensors', 'quant-shard.safetensors'
])
def test_runai_selects_safetensors(tmp_path, filename):
    model_uri = 's3://test-bucket/model'
    _write_cache_source(tmp_path, model_uri)
    if filename.startswith('quant'):
        (tmp_path / 'quant_model_description.json').write_text('{}')
    if filename == 'quant-shard.safetensors':
        index = dict(weight_map={'model.x': filename})
        (tmp_path / 'quant_model_weights.safetensors.index.json').write_text(json.dumps(index))
    requested = []

    class FakeStreamer:
        total_size = 4

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream_files(self, files, **kwargs):
            requested.extend(files)

        def get_tensors(self):
            yield 'model.x', torch.ones(1)

    fake_runai = SimpleNamespace(SafetensorsStreamer=FakeStreamer)
    with patch.dict('sys.modules', {'runai_model_streamer': fake_runai}), patch(
            'lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_s3_credentials', return_value=None):
        model = _Model()
        method = 'modelslim' if filename.startswith('quant') else None
        ModelWeightLoader(str(tmp_path), quant_method=method).load_model_weights(model)
    assert requested == [model_uri + '/' + filename]
    assert model.loaded['model.x'].tolist() == [1]


def test_runai_missing_shard_error_has_model_context(tmp_path):
    model_uri = 's3://test-bucket/missing-model'
    _write_cache_source(tmp_path, model_uri)

    class FakeStreamer:

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream_files(self, files, **kwargs):
            raise ValueError('File access error')

    fake_runai = SimpleNamespace(SafetensorsStreamer=FakeStreamer)
    with patch.dict('sys.modules', {'runai_model_streamer': fake_runai}), patch(
            'lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_s3_credentials', return_value=None):
        with pytest.raises(RuntimeError, match=model_uri) as error:
            ModelWeightLoader(str(tmp_path)).load_model_weights(_Model())
    assert model_uri + '/model.safetensors' in str(error.value)
    assert isinstance(error.value.__cause__, ValueError)


def test_runai_distributed_keeps_shard_order(tmp_path, monkeypatch):
    model_uri = 's3://test-bucket/model'
    _write_cache_source(tmp_path, model_uri)
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {'z': 'model-00002.safetensors', 'a': 'model-00001.safetensors'}
    }))
    requested = []

    class FakeStreamer:

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream_files(self, files, **kwargs):
            requested.append((files, kwargs))
            raise RuntimeError('stop before CUDA copy')

    with patch.dict('sys.modules', {'runai_model_streamer': SimpleNamespace(SafetensorsStreamer=FakeStreamer)}), \
            patch('lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_s3_credentials', return_value=None), \
            patch('lmdeploy.pytorch.weight_loader.model_weight_loader._envs.random_load_weight', True), \
            patch('lmdeploy.pytorch.weight_loader.model_weight_loader.np.random.shuffle') as shuffle:
        with pytest.raises(RuntimeError, match='Failed to load S3 safetensors'):
            ModelWeightLoader(str(tmp_path)).load_model_weights(_Model(), device='cuda',
                                                                runai_config={'distributed': True})
    assert requested[0][0] == [model_uri + '/model-00001.safetensors', model_uri + '/model-00002.safetensors']
    assert requested[0][1]['device'] == 'cuda'
    assert requested[0][1]['is_distributed'] is True
    shuffle.assert_not_called()


def test_runai_metadata_download_failure_preserves_cache(tmp_path):
    fake_runai = SimpleNamespace(pull_files=lambda *args, **kwargs: None)
    with patch.dict('sys.modules', {'runai_model_streamer': fake_runai}), patch(
            'lmdeploy.utils._get_runai_metadata_signature', return_value='metadata-v1'):
        with pytest.raises(FileNotFoundError, match='config.json'):
            get_model('s3://test-bucket/missing', download_dir=str(tmp_path))
    assert not list(tmp_path.glob('lmdeploy_runai_*'))


def test_runai_extra_config_validation():
    env = {'AWS_ENDPOINT_URL': 'http://example.invalid:8060'}
    configure_runai_streamer({'distributed': False, 'concurrency': 8, 'memory_limit': 0}, env=env)
    assert 'RUNAI_STREAMER_CONCURRENCY' not in env
    assert 'RUNAI_STREAMER_MEMORY_LIMIT' not in env
    assert 'LMDEPLOY_RUNAI_DISTRIBUTED' not in env
    configure_runai_streamer({'distributed': True}, env=env)
    runai_only_env = {'RUNAI_STREAMER_S3_ENDPOINT': 'https://s3.example.com'}
    configure_runai_streamer(env=runai_only_env)
    assert runai_only_env['AWS_ENDPOINT_URL_S3'] == 'https://s3.example.com'
    assert 'AWS_ENDPOINT_URL' not in runai_only_env
    for bad in ([], {'distributed': 1}, {'concurrency': True},
                {'memory_limit': -2}, {'unexpected': 1}):
        with pytest.raises(ValueError):
            configure_runai_streamer(bad, env={})


def test_runai_s3_endpoint_does_not_override_sts(monkeypatch):
    boto3 = pytest.importorskip('boto3')

    monkeypatch.setenv('RUNAI_STREAMER_S3_ENDPOINT', 'https://s3.example.com')
    monkeypatch.delenv('AWS_ENDPOINT_URL', raising=False)
    monkeypatch.delenv('AWS_ENDPOINT_URL_S3', raising=False)
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'example')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'example')
    configure_runai_streamer()
    assert boto3.client('s3', region_name='us-east-1').meta.endpoint_url == 'https://s3.example.com'
    assert boto3.client('sts', region_name='us-east-1').meta.endpoint_url != 'https://s3.example.com'


def test_runai_metadata_cache_is_endpoint_specific(tmp_path, monkeypatch):
    uri = 's3://bucket/vicuna-7b'
    monkeypatch.delenv('AWS_ENDPOINT_URL_S3', raising=False)

    def pull_metadata(_uri, dst, **_kwargs):
        (Path(dst) / 'config.json').write_text(json.dumps({'endpoint': get_runai_s3_endpoint()}))

    with patch.dict('sys.modules', {'runai_model_streamer': SimpleNamespace(pull_files=pull_metadata)}), patch(
            'lmdeploy.utils._get_runai_metadata_signature', return_value='metadata-v1'):
        monkeypatch.setenv('RUNAI_STREAMER_S3_ENDPOINT', 'https://first.example.com')
        configure_runai_streamer()
        first = get_model(uri, download_dir=str(tmp_path))
        monkeypatch.setenv('RUNAI_STREAMER_S3_ENDPOINT', 'https://second.example.com')
        configure_runai_streamer()
        second = get_model(uri, download_dir=str(tmp_path))
    assert first != second
    assert Path(first, 'config.json').read_text() != Path(second, 'config.json').read_text()
    assert first.endswith('-vicuna-7b')
    from lmdeploy.model import Vicuna
    assert Vicuna.match(first) == 'vicuna'


@pytest.mark.parametrize(('original', 'current'), [
    ('https://a.example.com', 'https://b.example.com'),
    (None, 'https://b.example.com'),
    ('https://a.example.com', None),
])
def test_runai_direct_cache_requires_matching_endpoint(tmp_path, monkeypatch, original, current):
    for key in ('RUNAI_STREAMER_S3_ENDPOINT', 'AWS_ENDPOINT_URL_S3', 'AWS_ENDPOINT_URL'):
        monkeypatch.delenv(key, raising=False)
    if original is not None:
        monkeypatch.setenv('AWS_ENDPOINT_URL_S3', original)
    uri = 's3://bucket/model'
    _write_cache_source(tmp_path, uri)
    assert get_runai_model_uri(tmp_path) == uri
    loader = ModelWeightLoader(str(tmp_path))

    if current is None:
        monkeypatch.delenv('AWS_ENDPOINT_URL_S3')
    else:
        monkeypatch.setenv('AWS_ENDPOINT_URL_S3', current)
    with pytest.raises(ValueError, match=f'different S3 endpoint.*{uri}'):
        ModelWeightLoader(str(tmp_path))
    with pytest.raises(ValueError, match=f'different S3 endpoint.*{uri}'):
        loader.load_model_weights(_Model())


def test_runai_legacy_cache_requires_original_uri(tmp_path):
    uri = 's3://bucket/model'
    (tmp_path / '.lmdeploy_runai_source.json').write_text(json.dumps({'model_uri': uri}))
    with pytest.raises(ValueError, match=f'no recorded S3 endpoint.*{uri}'):
        get_runai_model_uri(tmp_path)


@pytest.mark.parametrize(('profile_style', 'virtual', 'unsigned', 'host', 'path', 'signed'), [
    ('virtual', '0', '1', 'store.example.com', '/bucket', False),
    ('virtual', '0', '0', 'store.example.com', '/bucket', True),
    ('virtual', '1', 'true', 'bucket.store.example.com', '/', True),
    ('path', '1', '1', 'store.example.com', '/bucket', False),
])
def test_runai_metadata_requests_match_pull_files(tmp_path, monkeypatch, profile_style, virtual, unsigned,
                                                  host, path, signed):
    boto3 = pytest.importorskip('boto3')
    pytest.importorskip('runai_model_streamer_s3')
    runai = pytest.importorskip('runai_model_streamer')
    config = tmp_path / 'aws-config'
    config.write_text(f'[default]\ns3 =\n    addressing_style = {profile_style}\n')
    monkeypatch.setenv('AWS_CONFIG_FILE', str(config))
    monkeypatch.setenv('AWS_PROFILE', 'default')
    monkeypatch.setenv('RUNAI_STREAMER_S3_ENDPOINT', 'https://store.example.com')
    monkeypatch.setenv('RUNAI_STREAMER_NO_BOTO3_SESSION', '1')
    monkeypatch.setenv('RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING', virtual)
    monkeypatch.setenv('RUNAI_STREAMER_S3_UNSIGNED', unsigned)
    monkeypatch.setenv('AWS_ENDPOINT_URL_S3', 'https://store.example.com')
    session = boto3.Session(aws_access_key_id='test', aws_secret_access_key='test', region_name='us-east-1')
    monkeypatch.setattr(boto3, 'DEFAULT_SESSION', session)
    requests = []

    class RequestCaptured(Exception):
        pass

    def capture(request, **kwargs):
        url = urlsplit(request.url)
        requests.append((url.netloc, url.path, 'Authorization' in request.headers))
        raise RequestCaptured

    session.events.register('before-send.s3', capture)
    uri = 's3://bucket/model'
    with pytest.raises(RequestCaptured):
        _get_runai_metadata_signature(uri)
    with pytest.raises(RequestCaptured):
        runai.pull_files(uri, str(tmp_path))
    assert requests == [(host, path, signed)] * 2


def test_runai_metadata_cache_uses_full_signature(tmp_path):
    def pull_metadata(_uri, dst, **_kwargs):
        (Path(dst) / 'config.json').write_text('{}')

    uri = 's3://bucket/model'
    with patch.dict('sys.modules', {'runai_model_streamer': SimpleNamespace(pull_files=pull_metadata)}), patch(
            'lmdeploy.utils._get_runai_metadata_signature', return_value='0' * 64) as signature:
        first = get_model(uri, download_dir=str(tmp_path))
        signature.return_value = '0' * 63 + '1'
        second = get_model(uri, download_dir=str(tmp_path))
    assert first != second


def test_runai_metadata_cache_refreshes_after_remote_change(tmp_path):
    state = dict(config_etag='v1', config='{"version": 1}', weight_etag='weight-v1', tokenizer=False,
                 filename='model.safetensors')
    pulls = []

    class S3Client:

        def list_objects_v2(self, **kwargs):
            assert kwargs['Bucket'] == 'bucket'
            assert kwargs['Prefix'] == 'model/'
            objects = [
                {'Key': 'model/config.json', 'ETag': state['config_etag'], 'Size': len(state['config'])},
                {'Key': 'model/' + state['filename'], 'ETag': state['weight_etag'], 'Size': 100},
            ]
            if state['tokenizer']:
                objects.append({'Key': 'model/tokenizer.json', 'ETag': 'tokenizer-v1', 'Size': 2})
            return {'Contents': objects, 'IsTruncated': False}

    def pull_metadata(_uri, dst, allow_pattern):
        assert '*.safetensors' not in allow_pattern
        pulls.append(state['config_etag'])
        (Path(dst) / 'config.json').write_text(state['config'])
        if state['tokenizer']:
            (Path(dst) / 'tokenizer.json').write_text('{}')

    modules = {
        'boto3': SimpleNamespace(client=Mock(return_value=S3Client())),
        'botocore': SimpleNamespace(UNSIGNED=object()),
        'botocore.config': SimpleNamespace(Config=Mock()),
        'runai_model_streamer': SimpleNamespace(pull_files=pull_metadata),
    }
    with patch.dict('sys.modules', modules):
        first = get_model('s3://bucket/model', download_dir=str(tmp_path))
        assert get_model('s3://bucket/model', download_dir=str(tmp_path)) == first
        assert ModelWeightLoader(first, quant_method='modelslim')._runai_weight == 'model.safetensors'
        state['weight_etag'] = 'weight-v2'
        assert get_model('s3://bucket/model', download_dir=str(tmp_path)) == first
        state['config_etag'] = 'v2'
        state['config'] = '{"version": 2}'
        second = get_model('s3://bucket/model', download_dir=str(tmp_path))
        state['tokenizer'] = True
        third = get_model('s3://bucket/model', download_dir=str(tmp_path))
        state['filename'] = 'quant_model_weights.safetensors'
        fourth = get_model('s3://bucket/model', download_dir=str(tmp_path))
        assert ModelWeightLoader(fourth, quant_method='modelslim')._runai_weight == state['filename']

    assert len(pulls) == 4
    assert len({first, second, third, fourth}) == 4
    assert json.loads(Path(first, 'config.json').read_text()) == {'version': 1}
    assert json.loads(Path(second, 'config.json').read_text()) == {'version': 2}
    assert Path(third, 'tokenizer.json').exists()


def test_runai_loader_options_do_not_leak_between_engines(tmp_path, monkeypatch):
    monkeypatch.setenv('RUNAI_STREAMER_CONCURRENCY', '2')
    monkeypatch.delenv('RUNAI_STREAMER_MEMORY_LIMIT', raising=False)
    _write_cache_source(tmp_path, 's3://bucket/model')
    seen = []

    class FakeStreamer:

        def __enter__(self):
            seen.append((os.environ.get('RUNAI_STREAMER_CONCURRENCY'), os.environ.get('RUNAI_STREAMER_MEMORY_LIMIT')))
            return self

        def __exit__(self, *args):
            pass

        def stream_files(self, *_args, **_kwargs):
            pass

        def get_tensors(self):
            return iter(())

        total_size = 0

    with patch.dict('sys.modules', {'runai_model_streamer': SimpleNamespace(SafetensorsStreamer=FakeStreamer)}), \
            patch('lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_s3_credentials', return_value=None):
        for config in ({'concurrency': 8, 'memory_limit': 0}, {'concurrency': 4}):
            ModelWeightLoader(str(tmp_path)).load_model_weights(_Model(), runai_config=config)
            assert os.environ['RUNAI_STREAMER_CONCURRENCY'] == '2'
            assert 'RUNAI_STREAMER_MEMORY_LIMIT' not in os.environ
    assert seen == [('8', '0'), ('4', None)]


def test_runai_pathlike_and_config_positional_compatibility(tmp_path):
    assert not is_runai_model(tmp_path)
    params = inspect.signature(PytorchEngineConfig).parameters
    assert params['revision'].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params['model_loader_extra_config'].kind is inspect.Parameter.KEYWORD_ONLY


def test_runai_tp_draft_guard():
    from lmdeploy.pytorch.engine.engine import _validate_runai_speculative_loading

    draft = SimpleNamespace(model='s3://bucket/draft', dist_config=SimpleNamespace(tp=1))
    with pytest.raises(ValueError, match='can deadlock'):
        _validate_runai_speculative_loading(draft, SimpleNamespace(tp=2), False)
    _validate_runai_speculative_loading(draft, SimpleNamespace(tp=1), False)
    _validate_runai_speculative_loading(draft, SimpleNamespace(tp=2), True)


def test_runai_mp_draft_guard_precedes_engine_spawn():
    from lmdeploy.pytorch.engine.engine import ConfigBuilder, Engine

    config = PytorchEngineConfig(tp=2, enable_mp_engine=True)
    draft = SimpleNamespace(model='s3://bucket/draft', dist_config=SimpleNamespace(tp=1))
    with patch.object(ConfigBuilder, 'normalize_dp', return_value=config), \
            patch.object(ConfigBuilder, 'build_dist_config', return_value=SimpleNamespace(tp=2)), \
            patch.object(ConfigBuilder, 'build_cache_config', return_value=object()), \
            patch.object(ConfigBuilder, 'build_specdecode_config', return_value=draft), \
            patch('lmdeploy.pytorch.engine.mp_engine.build_mp_engine') as spawn:
        with pytest.raises(ValueError, match='can deadlock'):
            Engine.from_pretrained('/target', engine_config=config,
                                   speculative_config=SimpleNamespace(model='s3://bucket/draft'))
    spawn.assert_not_called()


def test_runai_cli_rejects_invalid_loader_before_download():
    from lmdeploy.cli import entrypoint

    args = SimpleNamespace(model_path='s3://bucket/model', load_format='runai_streamer',
                           model_loader_extra_config=None, backend='turbomind', run=lambda _args: None)
    with patch.object(entrypoint.CLI, 'add_parsers'), patch.object(entrypoint.SubCliServe, 'add_parsers'), \
            patch.object(entrypoint.SubCliLite, 'add_parsers'), \
            patch.object(entrypoint.CLI.parser, 'parse_args', return_value=args), \
            patch('lmdeploy.utils.get_model', side_effect=AssertionError('must not download')):
        with pytest.raises(ValueError, match='PyTorch engine'):
            entrypoint.run()


def test_runai_s3_credentials_pass_custom_endpoint(monkeypatch):
    class S3Credentials:

        def __init__(self, endpoint, region_name):
            self.endpoint = endpoint
            self.region_name = region_name

    monkeypatch.setenv('AWS_ENDPOINT_URL', 'https://s3.example.com')
    monkeypatch.delenv('RUNAI_STREAMER_S3_ENDPOINT', raising=False)
    monkeypatch.setenv('AWS_DEFAULT_REGION', 'us-east-1')
    s3_module = ModuleType('runai_model_streamer_s3.credentials.credentials')
    s3_module.S3Credentials = S3Credentials
    with patch.dict('sys.modules', {'runai_model_streamer_s3.credentials.credentials': s3_module}):
        credentials = get_runai_s3_credentials()
    assert isinstance(credentials, S3Credentials)
    assert credentials.endpoint == 'https://s3.example.com'
    assert credentials.region_name == 'us-east-1'


def test_ray_workers_receive_s3_settings(monkeypatch):
    from lmdeploy.pytorch.engine.executor import ray_executor

    monkeypatch.setenv('AWS_ENDPOINT_URL', 'https://s3.example.com')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'must-not-reach-ray')
    monkeypatch.setenv('RUNAI_STREAMER_CONCURRENCY', '4')
    monkeypatch.setenv('LMDEPLOY_RUNAI_CACHE_DIR', '/tmp/model-metadata')
    monkeypatch.setattr(ray_executor._envs, 'get_all_envs', lambda: {})
    assert 'AWS_ENDPOINT_URL' not in ray_executor._update_runtime_envs({})['env_vars']
    env_vars = ray_executor._update_runtime_envs({}, include_runai=True)['env_vars']
    assert env_vars['AWS_ENDPOINT_URL'] == 'https://s3.example.com'
    assert env_vars['RUNAI_STREAMER_CONCURRENCY'] == '4'
    assert 'LMDEPLOY_RUNAI_DISTRIBUTED' not in env_vars
    assert env_vars['LMDEPLOY_RUNAI_CACHE_DIR'] == '/tmp/model-metadata'
    assert 'AWS_SECRET_ACCESS_KEY' not in env_vars


def test_ray_worker_prepares_its_own_metadata_cache():
    from lmdeploy.pytorch.engine.executor import ray_executor

    draft = SimpleNamespace(model='/driver/cache/draft')
    def worker_get_model(uri, download_dir):
        assert download_dir == '/driver/cache'
        return '/worker/cache/' + uri.rsplit('/', 1)[-1]

    with patch.object(ray_executor, 'get_model', side_effect=worker_get_model):
        model_path, worker_draft = ray_executor._prepare_runai_worker_paths(
            '/driver/cache/target', draft, 's3://bucket/target', 's3://bucket/draft')
    assert model_path == '/worker/cache/target'
    assert worker_draft.model == '/worker/cache/draft'
    assert draft.model == '/driver/cache/draft'


def test_local_safetensors_loader_unchanged(tmp_path):
    save_file({'model.x': torch.arange(4, dtype=torch.float32)}, str(tmp_path / 'model.safetensors'))
    model = _Model()
    ModelWeightLoader(str(tmp_path)).load_model_weights(model)
    assert model.loaded['model.x'].tolist() == [0, 1, 2, 3]


def test_runai_017_tensor_names_contract(tmp_path):
    runai_model_streamer = pytest.importorskip('runai_model_streamer')
    path = tmp_path / 'model.safetensors'
    save_file({'keep': torch.ones(2), 'skip': torch.zeros(2)}, str(path))
    with runai_model_streamer.SafetensorsStreamer() as streamer:
        streamer.stream_files([str(path)], device='cpu', is_distributed=False, tensor_names=['keep'], owned=True)
        tensors = list(streamer.get_tensors())
    assert len(tensors) == 1 and tensors[0][0] == 'keep'
