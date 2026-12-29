# Copyright (c) OpenMMLab. All rights reserved.
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast


@pytest.mark.parametrize('backend, template_kwargs, expected_length', [
    ('lmdeploy-chat', None, 6),
    ('vllm-chat', {'return_dict': False}, 6),
    ('sglang-oai-chat', {'return_dict': True, 'enable_thinking': True}, 7),
    ('lmdeploy-chat', {'return_tensors': 'np'}, 6),
    ('vllm-chat', {'return_tensors': 'pt', 'return_dict': False}, 6),
    ('lmdeploy-chat', {'tokenizer_kwargs': {'return_overflowing_tokens': True, 'return_special_tokens_mask': True}}, 6),
    ('lmdeploy', None, 4),
])
def test_sharegpt_prompt_length(tmp_path, monkeypatch, backend, template_kwargs, expected_length):
    pytest.importorskip('resource')
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / 'benchmark'))
    from profile_restful_api import sample_sharegpt_requests

    base = Tokenizer(WordLevel({'<unk>': 0}, unk_token='<unk>'))
    base.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base,
        chat_template='user {{ messages[0].content }}{% if add_generation_prompt %} assistant{% endif %}'
        '{% if enable_thinking %} think{% endif %}',
    )
    dataset = tmp_path / 'sharegpt.json'
    dataset.write_text(json.dumps([{'conversations': [{'value': 'one two three four'}, {'value': 'a b c d'}]}]))

    rows = sample_sharegpt_requests(str(dataset), 1, tokenizer, backend=backend, chat_template_kwargs=template_kwargs)

    assert [row.prompt_len for row in rows] == [expected_length]
