import json
import re

import pytest
from jsonschema import validate

from lmdeploy import pipeline
from lmdeploy.messages import GenerationConfig, PytorchEngineConfig, TurbomindEngineConfig
from tests.hf_cache import cached_model

MODEL_IDS = [
    'Qwen/Qwen3-0.6B',
    'Qwen/Qwen3-VL-2B-Instruct'
]

BACKEND_FACTORIES = [
    ('tm', lambda: TurbomindEngineConfig(max_batch_size=2, session_len=1024, cache_max_entry_count=0.1)),
    ('pt', lambda: PytorchEngineConfig(max_batch_size=1, session_len=1024, cache_max_entry_count=0.1)),
]

SCHEMA_MAP = {
    'json_schema': {
        'type': 'object',
        'properties': {
            'name': {
                'type': 'string'
            },
            'skills': {
                'type': 'array',
                'items': {
                    'type': 'string',
                    'maxLength': 10
                },
                'minItems': 3,
                'maxItems': 10,
            },
            'work history': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'company': {
                            'type': 'string'
                        },
                        'duration': {
                            'type': 'string'
                        },
                    },
                    'required': ['company'],
                },
            },
        },
        'required': ['name', 'skills', 'work history'],
    },
    'regex_schema': 'call me [A-Za-z]{1,10}',
    'json_object': None,
    'structural_tag': {
        'type': 'structural_tag',
        'format': {
            'type': 'tag',
            'begin': '<answer>',
            'content': {'type': 'regex', 'pattern': '[0-9]{1,3}'},
            'end': '</answer>'
        }
    },
}

MIXED_SCHEMA = {
    'type': 'object',
    'properties': {
        'name': {
            'type': 'string'
        },
        'age': {
            'type': 'integer'
        },
    },
    'required': ['name', 'age'],
    'additionalProperties': False,
}


@pytest.mark.parametrize('model_id', MODEL_IDS)
@pytest.mark.parametrize('backend_name,backend_factory', BACKEND_FACTORIES)
@pytest.mark.parametrize('schema_type', list(SCHEMA_MAP.keys()) + [None])
def test_guided_matrix(model_id, backend_name, backend_factory, schema_type):
    pipe = pipeline(
        cached_model(model_id),
        backend_config=backend_factory(),
        log_level='INFO',
        trust_remote_code=True,
    )

    if schema_type is None:
        enable_guide = False
    else:
        enable_guide = True
        response_format = {'type': schema_type}
        schema = SCHEMA_MAP[schema_type]
        if schema_type == 'json_schema':
            response_format[schema_type] = dict(name='test', schema=schema)
        elif schema_type == 'regex_schema':
            response_format[schema_type] = schema
        elif schema_type == 'structural_tag':
            response_format = schema
    try:
        if enable_guide:
            gen_config = GenerationConfig(response_format=response_format)
        else:
            gen_config = GenerationConfig()

        response = pipe(['Make a self introduction please.'] * 3, gen_config=gen_config)
        assert response and response[0].text

        if enable_guide:
            if schema_type == 'json_schema':
                validate(instance=json.loads(response[0].text), schema=schema)
            elif schema_type == 'json_object':
                validate(instance=json.loads(response[0].text), schema={'type': 'object', 'additionalProperties': True})
            elif schema_type == 'regex_schema':
                assert re.fullmatch(schema, response[0].text)
            elif schema_type == 'structural_tag':
                pattern = r'<answer>([0-9]{1,3})</answer>'
                m = re.fullmatch(pattern, response[0].text)
                assert m, f'structural_tag output {response[0].text!r} does not match {pattern}'
    finally:
        pipe.close()


@pytest.mark.parametrize('model_id', MODEL_IDS)
@pytest.mark.parametrize('backend_name,backend_factory', BACKEND_FACTORIES)
def test_mix_guided_matrix(model_id, backend_name, backend_factory):
    pipe = pipeline(
        cached_model(model_id),
        backend_config=backend_factory(),
        log_level='INFO',
        trust_remote_code=True,
    )

    schema_type = 'json_schema'
    response_format = {'type': schema_type}
    schema = MIXED_SCHEMA
    response_format[schema_type] = dict(name='test', schema=schema)

    prompts = ['Make a self introduction please.'] * 4
    try:
        gen_config = [
            GenerationConfig(max_new_tokens=128, response_format=response_format)
            if idx % 3 == 0 else None for idx in range(4)
        ]

        responses = pipe.batch_infer(prompts, gen_config=gen_config)

        for resp, c in zip(responses, gen_config):
            if c is None:
                # Unguided generation: ensure we get some text, and that it does not
                # accidentally produce JSON that conforms to the guided schema.
                assert resp and resp.text
                try:
                    data = json.loads(resp.text)
                except json.JSONDecodeError:
                    # Not valid JSON, so it cannot conform to the schema.
                    continue
                else:
                    try:
                        validate(instance=data, schema=schema)
                    except Exception:
                        # JSON is present but does not satisfy the schema.
                        continue
                    else:
                        pytest.fail('Unguided generation unexpectedly produced schema-conformant JSON')
            else:
                validate(instance=json.loads(resp.text), schema=schema)
    finally:
        pipe.close()
