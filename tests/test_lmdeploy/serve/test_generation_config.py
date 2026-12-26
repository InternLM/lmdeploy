# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from pydantic import BaseModel, ConfigDict

from lmdeploy.messages import GenerationConfig
from lmdeploy.serve.core import generation_config as generation_config_module
from lmdeploy.serve.core.generation_config import (
    build_generation_config,
    extract_request_gen_config,
    merge_gen_config,
    resolve_default_gen_config,
)
from lmdeploy.serve.openai.chat_completions.validation import check_request as check_chat_request
from lmdeploy.serve.openai.endpoints.completions import check_request as check_completion_request
from lmdeploy.serve.openai.endpoints.generate import check_request as check_generate_request
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, CompletionRequest, GenerateReqInput
from lmdeploy.serve.openai.responses import ResponsesRequest

_DEFAULTS = GenerationConfig()


class _FakeEngineConfig:
    logprobs_mode = None


class _FakeSessionManager:

    def has(self, session_id):
        return False


class _FakeServerContext:

    response_parser_cls = None

    def __init__(self):
        self.async_engine = SimpleNamespace(
            backend_config=_FakeEngineConfig(),
            session_mgr=_FakeSessionManager(),
        )

    @property
    def engine_config(self):
        return self.async_engine.backend_config

    @property
    def session_manager(self):
        return self.async_engine.session_mgr


def test_merge_gen_config_priority():
    merged = merge_gen_config(
        {'temperature': 0.2},
        {'temperature': 0.5, 'top_k': 10},
    )
    assert merged == {'temperature': 0.2, 'top_k': 10}


def test_merge_gen_config_uses_server_defaults():
    merged = merge_gen_config({}, {'temperature': 0.5})
    assert merged == {'temperature': 0.5}


def test_extract_request_gen_config_only_explicit_fields():
    request = ChatCompletionRequest(model='test', messages=[{'role': 'user', 'content': 'hi'}], temperature=0.3)
    values = extract_request_gen_config(request)
    assert values == {'temperature': 0.3}


class _RequestWithExtraAllow(BaseModel):
    model_config = ConfigDict(extra='allow')

    temperature: float | None = None


def test_extract_request_gen_config_ignores_undeclared_fields():
    request = _RequestWithExtraAllow(temperature=0.3, return_ppl=True)
    assert extract_request_gen_config(request) == {'temperature': 0.3}


def test_responses_request_ignores_unknown_generation_fields():
    request = ResponsesRequest(model='fake-model', input='hi', return_ppl=True)
    assert 'return_ppl' not in request.model_dump()
    gen_config = build_generation_config(request, {})
    assert gen_config.return_ppl is False


def test_build_generation_config_from_merged_values():
    request = ChatCompletionRequest(model='test', messages=[{'role': 'user', 'content': 'hi'}], temperature=0.2)
    gen_config = build_generation_config(
        request,
        {'top_k': 5},
        max_new_tokens=32,
    )
    assert gen_config.temperature == 0.2
    assert gen_config.top_k == 5
    assert gen_config.max_new_tokens == 32
    assert gen_config.do_sample is True


def test_build_generation_config_max_new_tokens_defaults_to_none():
    request = CompletionRequest(model='test', prompt='hello')
    gen_config = build_generation_config(request, {})
    assert gen_config.max_new_tokens is None


def test_build_generation_config_uses_generation_config_defaults():
    request = CompletionRequest(model='test', prompt='hello')
    gen_config = build_generation_config(request, {})
    assert gen_config.temperature == _DEFAULTS.temperature
    assert gen_config.top_k == _DEFAULTS.top_k


@pytest.mark.parametrize('request_cls, payload, check_request', [
    (ChatCompletionRequest, {'model': 'test', 'messages': [{'role': 'user', 'content': 'hi'}]}, check_chat_request),
    (CompletionRequest, {'model': 'test', 'prompt': 'hi'}, check_completion_request),
    (GenerateReqInput, {'prompt': 'hi'}, check_generate_request),
])
@pytest.mark.parametrize('top_k', [None, -2, -1, 0, 1, 20])
def test_request_top_k_validation_and_merge(request_cls, payload, check_request, top_k):
    request = request_cls(**payload, top_k=top_k)
    error = check_request(request, _FakeServerContext())
    if top_k == -2:
        assert 'top_k' in error
        return
    assert error == ''
    config = build_generation_config(request, {'top_k': 10, 'temperature': 0.6})
    assert config.top_k == (10 if top_k is None else max(0, top_k))
    assert config.temperature == 0.6


@pytest.mark.parametrize('request_temperature, defaults, expected', [
    (None, {}, 1.0),
    (None, {'temperature': 0.6}, 0.6),
    (0.0, {'temperature': 0.6}, 0.0),
    (0.8, {'temperature': 0.6}, 0.8),
    (1.0, {'temperature': 0.6}, 1.0),
])
def test_temperature_fallback_and_overrides(request_temperature, defaults, expected):
    request = CompletionRequest(model='test', prompt='hi', temperature=request_temperature)
    assert build_generation_config(request, defaults).temperature == expected


@pytest.mark.parametrize('source', ['auto', 'path'])
def test_model_sampling_defaults_and_request_overrides(tmp_path, source):
    (tmp_path / 'generation_config.json').write_text(json.dumps({
        'do_sample': True, 'temperature': 0.6, 'top_k': -1,
    }))
    defaults = resolve_default_gen_config('auto' if source == 'auto' else str(tmp_path), str(tmp_path), False)
    request = CompletionRequest(model='test', prompt='hi')
    config = build_generation_config(request, defaults)
    assert config.top_k == 0
    assert config.temperature == 0.6

    override = CompletionRequest(model='test', prompt='hi', top_k=5, temperature=0.8)
    config = build_generation_config(override, defaults)
    assert config.top_k == 5
    assert config.temperature == 0.8


@pytest.mark.parametrize('request_top_k, defaults, expected', [
    (None, {}, 0),
    (None, {'temperature': 1.0, 'top_p': 0.95}, 0),
    (None, {'top_k': 20}, 20),
    (0, {'top_k': 20}, 0),
    (5, {'top_k': 20}, 5),
])
def test_build_generation_config_top_k_fallback_and_overrides(request_top_k, defaults, expected):
    request = CompletionRequest(model='test', prompt='hello', top_k=request_top_k)
    assert build_generation_config(request, defaults).top_k == expected


def test_build_generation_config_ignores_unsupported_defaults():
    request = CompletionRequest(model='test', prompt='hello')
    gen_config = build_generation_config(
        request,
        {
            'temperature': 0.6,
            'eos_token_id': 2,
            'pad_token_id': 0,
            'transformers_version': '5.12.1',
        },
    )
    assert gen_config.temperature == 0.6


def test_completion_request_max_tokens_is_optional():
    request = CompletionRequest(model='test', prompt='hello')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert request.max_tokens is None


def test_generate_request_sampling_defaults_match_chat_request():
    chat_request = ChatCompletionRequest(model='test', messages=[{'role': 'user', 'content': 'hello'}])
    generate_request = GenerateReqInput(prompt='hello')
    for name in ('temperature', 'top_p', 'top_k', 'min_p'):
        assert getattr(generate_request, name) == getattr(chat_request, name)


def test_generate_request_repetition_penalty_changes_pytorch_sampling():
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.serve.openai.endpoints.common import build_serving_generation_config

    request = GenerateReqInput(prompt='Repeat.', repetition_penalty=1.5, top_k=1)
    server_context = SimpleNamespace(default_gen_config={'repetition_penalty': 1.0})
    config = build_serving_generation_config(request, server_context)
    params = SamplingParam.from_gen_config(config)
    processor = FusedLogitsProcessor(
        SamplingInputs(repetition_penalty=torch.tensor([params.repetition_penalty]),
                       generated_ids=torch.tensor([[0, 1]]),
                       logits_processors=[[]],
                       max_num_logprobs=-1,
                       max_top_k=params.top_k))
    logits, _ = asyncio.run(processor(torch.tensor([[6., -2., 5.]])))
    torch.testing.assert_close(logits, torch.tensor([[4., -3., 5.]]))
    assert processor.sampling(logits).item() == 2


def test_generate_request_accepts_none_sampling_defaults():
    request = GenerateReqInput(prompt='hello')
    assert check_generate_request(request, _FakeServerContext()) == ''


def test_generate_request_sampling_merge_uses_server_defaults():
    request = GenerateReqInput(prompt='hello')
    gen_config = build_generation_config(
        request,
        {
            'temperature': 0.2,
            'top_p': 0.3,
            'top_k': 7,
            'min_p': 0.1,
        },
        max_new_tokens=request.max_tokens,
    )
    assert gen_config.temperature == 0.2
    assert gen_config.top_p == 0.3
    assert gen_config.top_k == 7
    assert gen_config.min_p == 0.1


@patch.object(generation_config_module, '_load_hf_generation_config')
def test_resolve_default_gen_config_auto(mock_load):
    mock_load.return_value = {
        'temperature': 0.6,
        'top_p': 0.8,
        'max_new_tokens': 2048,
        'eos_token_id': 2,
        'transformers_version': '5.12.1',
    }
    config = resolve_default_gen_config('auto', '/fake/model', False)
    assert config == {
        'temperature': 0.6,
        'top_p': 0.8,
        'max_new_tokens': 2048,
    }
    mock_load.assert_called_once_with('/fake/model', False)


def test_resolve_default_gen_config_lmdeploy():
    config = resolve_default_gen_config('lmdeploy', '/fake/model', False)
    assert config == {}


@pytest.mark.parametrize('source', ['auto', 'path'])
@pytest.mark.parametrize('top_k', [None, 0, 20, 50])
def test_resolve_default_gen_config_preserves_explicit_top_k(tmp_path, source, top_k):
    config = {'do_sample': True, 'temperature': 1.0}
    if top_k is not None:
        config['top_k'] = top_k
    (tmp_path / 'generation_config.json').write_text(json.dumps(config))

    defaults = resolve_default_gen_config('auto' if source == 'auto' else str(tmp_path), str(tmp_path), False)
    assert defaults['temperature'] == 1.0
    assert ('top_k' in defaults) == (top_k is not None)
    request = CompletionRequest(model='test', prompt='hello')
    assert build_generation_config(request, defaults).top_k == (0 if top_k is None else top_k)

    override = CompletionRequest(model='test', prompt='hello', top_k=5)
    assert build_generation_config(override, defaults).top_k == 5


@pytest.mark.parametrize('contents', [None, '{invalid json'])
def test_resolve_default_gen_config_missing_or_invalid_file(tmp_path, contents):
    if contents is not None:
        (tmp_path / 'generation_config.json').write_text(contents)
    assert resolve_default_gen_config('auto', str(tmp_path), False) == {}


@pytest.mark.parametrize('source', ['auto', 'path'])
@pytest.mark.parametrize('field', ['top_k', 'top_p', 'temperature', 'min_p'])
def test_resolve_default_gen_config_null_sampling_value_is_unset(tmp_path, source, field):
    (tmp_path / 'generation_config.json').write_text(json.dumps({field: None}))

    defaults = resolve_default_gen_config('auto' if source == 'auto' else str(tmp_path), str(tmp_path), False)
    assert field not in defaults
    request = CompletionRequest(model='test', prompt='hello')
    assert getattr(build_generation_config(request, defaults), field) == getattr(_DEFAULTS, field)


@pytest.mark.parametrize('source', ['auto', 'path'])
@pytest.mark.parametrize('field', ['top_k', 'temperature', 'min_p'])
def test_resolve_default_gen_config_preserves_zero_sampling_value(tmp_path, source, field):
    (tmp_path / 'generation_config.json').write_text(json.dumps({field: 0}))

    defaults = resolve_default_gen_config('auto' if source == 'auto' else str(tmp_path), str(tmp_path), False)
    assert defaults[field] == 0
    request = CompletionRequest(model='test', prompt='hello')
    assert getattr(build_generation_config(request, defaults), field) == 0


@pytest.mark.parametrize('source', ['auto', 'path'])
def test_resolve_default_gen_config_mixed_null_and_explicit_values(tmp_path, source):
    config = {'top_k': 50, 'top_p': 0.95, 'temperature': 0, 'min_p': None}
    (tmp_path / 'generation_config.json').write_text(json.dumps(config))

    defaults = resolve_default_gen_config('auto' if source == 'auto' else str(tmp_path), str(tmp_path), False)
    assert defaults == {'top_k': 50, 'top_p': 0.95, 'temperature': 0}
    request = CompletionRequest(model='test', prompt='hello')
    gen_config = build_generation_config(request, defaults)
    assert gen_config.top_k == 50
    assert gen_config.top_p == 0.95
    assert gen_config.temperature == 0
    assert gen_config.min_p == _DEFAULTS.min_p


@pytest.mark.parametrize('source', ['auto', 'path'])
@pytest.mark.parametrize('export', ['dict', 'json_file'])
def test_resolve_default_gen_config_full_hf_export_with_nulls(tmp_path, source, export):
    from transformers import GenerationConfig as HFGenerationConfig

    hf_config = HFGenerationConfig(top_k=None, top_p=None, temperature=None, min_p=None, repetition_penalty=1.1)
    config_file = tmp_path / 'generation_config.json'
    if export == 'dict':
        config_file.write_text(json.dumps(hf_config.to_dict()))
    else:
        hf_config.to_json_file(config_file, use_diff=False)
    contents = json.loads(config_file.read_text())
    assert all(field in contents and contents[field] is None for field in ('top_k', 'top_p', 'temperature', 'min_p'))

    defaults = resolve_default_gen_config('auto' if source == 'auto' else str(tmp_path), str(tmp_path), False)
    request = CompletionRequest(model='test', prompt='hello')
    gen_config = build_generation_config(request, defaults)
    for field in ('top_k', 'top_p', 'temperature', 'min_p'):
        assert getattr(gen_config, field) == getattr(_DEFAULTS, field)
    assert gen_config.repetition_penalty == 1.1


def test_completion_request_sampling_merge():
    request = CompletionRequest(model='test', prompt='hello')
    gen_config = build_generation_config(request, {'temperature': 0.9})
    assert gen_config.temperature == 0.9
    assert gen_config.top_k == _DEFAULTS.top_k


def test_build_generation_config_extra_kwargs_override_server_defaults():
    request = CompletionRequest(model='test', prompt='hello')
    defaults = {
        'temperature': 0.7,
        'stop_words': ['<|default_stop|>'],
        'random_seed': 42,
        'logprobs': 2,
    }
    gen_config = build_generation_config(
        request,
        defaults,
        stop_words=['<|override|>'],
        random_seed=7,
        logprobs=None,
    )
    assert gen_config.temperature == 0.7
    assert gen_config.stop_words == ['<|override|>']
    assert gen_config.random_seed == 7
    assert gen_config.logprobs is None


def test_build_generation_config_extra_kwargs_none_with_overlapping_defaults():
    from lmdeploy.serve.openai.responses.request import to_generation_config

    defaults = {
        'temperature': 0.6,
        'stop_words': ['<|end|>'],
        'random_seed': 123,
        'response_format': {'type': 'text'},
    }
    request = ResponsesRequest(model='test', input='hello')
    gen_config = to_generation_config(request, defaults)
    assert gen_config.temperature == 0.6
    assert gen_config.stop_words is None
    assert gen_config.random_seed is None
    assert gen_config.response_format is None


@pytest.mark.parametrize('contents', ['[]', 'null', '"invalid"', '123'])
def test_resolve_default_gen_config_non_object_json(tmp_path, contents):
    (tmp_path / 'generation_config.json').write_text(contents)
    assert resolve_default_gen_config('auto', str(tmp_path), False) == {}
