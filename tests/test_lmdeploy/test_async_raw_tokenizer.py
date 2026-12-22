# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import threading
from types import SimpleNamespace

import pytest

from lmdeploy.serve.processors.multimodal import MultimodalProcessor


class _Tokenizer:
    model = SimpleNamespace(model=SimpleNamespace(is_fast=True))

    def encode(self, prompt, add_bos):
        assert add_bos
        return [threading.get_ident(), len(prompt)]


@pytest.mark.parametrize('enabled', [True, False])
def test_raw_tokenization_worker(monkeypatch, enabled):
    monkeypatch.setenv('LMDEPLOY_ASYNC_RAW_TEXT_TOKENIZER', str(int(enabled)))
    processor = MultimodalProcessor(_Tokenizer(), None, backend='pytorch')
    try:
        result = asyncio.run(processor._get_text_prompt_input('test', False, None))
        ident, size = result['input_ids']
        assert (ident != threading.get_ident()) == enabled
        assert size == len(result['prompt'])
    finally:
        processor.close()
    assert processor._raw_text_executor is None
