# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer as FastTokenizer
from tokenizers import decoders, models
from transformers import PreTrainedTokenizerFast
from transformers.convert_slow_tokenizer import bytes_to_unicode

from lmdeploy.messages import EngineOutput, GenerationConfig, ResponseType
from lmdeploy.serve.core.async_engine import AsyncEngine, PreprocessedRequest
from lmdeploy.tokenizer import DetokenizeState, HuggingFaceTokenizer, Tokenizer


@pytest.fixture
def tokenizer():
    alphabet = bytes_to_unicode()
    model = models.WordLevel({ch: i for i, ch in alphabet.items()})
    backend = FastTokenizer(model)
    backend.decoder = decoders.ByteLevel()
    hf = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<eos>')
    assert hf.eos_token_id == 256
    wrapper = object.__new__(Tokenizer)
    wrapper.model = object.__new__(HuggingFaceTokenizer)
    wrapper.model.model = hf
    return wrapper


def decode(tokenizer, ids, chunks, skip, emitted):
    state = DetokenizeState(len(ids), emitted_prefix_chars=emitted)
    outputs = []
    ids = ids.copy()
    for batch in chunks:
        ids.extend(batch)
        text, state = tokenizer.detokenize_incrementally(ids, state, skip_special_tokens=skip)
        outputs.append((text, state.emitted_prefix_chars, state.read_offset == len(state.prev_tokens)))
    return outputs


@pytest.mark.parametrize('skip', [False, True])
@pytest.mark.parametrize('emitted', [None, 0])
@pytest.mark.parametrize('cut', [1, 2, 3])
def test_bytelevel_pd_context_preserves_utf8_at_both_boundaries(tokenizer, skip, emitted, cut):
    code = list('🌿'.encode())
    # The suffix starts inside a character. It ends with another partial
    # character. Only four of its sixteen tokens are visible when skipping.
    prompt = [42] * 32 + code + [256] * 12 + code[:cut]
    tail = tokenizer.detokenize_context(prompt, skip)
    assert tail == prompt[-16:]
    chunks = [[], code[cut:], [256], [0xef, 0xbf], [0xbd], [0x80, 65], [66, 67]]
    assert decode(tokenizer, tail, chunks, skip, emitted) == decode(tokenizer, prompt, chunks, skip, emitted)


@pytest.mark.parametrize('visible_bytes', [3, 4])
def test_pd_context_byte_threshold(tokenizer, visible_bytes):
    # Skipping EOS leaves either three or four single-byte symbols in the same 16-ID window.
    prompt = [65] * 32 + [66] * visible_bytes + [256] * (16 - visible_bytes)
    expected = prompt if visible_bytes == 3 else prompt[-16:]
    assert tokenizer.detokenize_context(prompt, skip_special_tokens=True) == expected
    assert tokenizer.detokenize_context(prompt, skip_special_tokens=False) == prompt[-16:]


def test_pd_context_fallback(tokenizer):
    for prompt in ([65] * 11, [65] * 17 + [256] * 13, [65] * 17 + [9999] * 16):
        result = tokenizer.detokenize_context(prompt, True)
        assert result == prompt and result is not prompt
    prompt = [65] * 4096
    tokenizer.model.model.backend_tokenizer.decoder = decoders.Sequence([decoders.ByteLevel()])
    assert tokenizer.detokenize_context(prompt, True) == prompt


@pytest.mark.parametrize('pd', ['local', 'legacy', 'handoff'])
def test_pd_generate_preserves_input_and_output_counts(tokenizer, pd, monkeypatch):
    from lmdeploy.serve.core.async_engine import metrics_processor

    updates = []
    monkeypatch.setattr(metrics_processor, 'queue_update', updates.append)
    prompt = list(b'Z' * 1024)
    contexts = []
    decode_step = tokenizer.detokenize_incrementally

    def observed(ids, state, **kwargs):
        contexts.append(state.ids_offset)
        return decode_step(ids, state, **kwargs)

    tokenizer.detokenize_incrementally = observed

    @asynccontextmanager
    async def request_handle(pd_receive=False):
        assert pd_receive == (pd == 'handoff')
        yield object()

    @asynccontextmanager
    async def safe_run(*args, **kwargs):
        assert kwargs['input_ids'] == prompt

        async def generate():
            yield EngineOutput(ResponseType.SUCCESS, [65])
            yield EngineOutput(ResponseType.FINISH, [66, 67])

        yield generate()

    session = SimpleNamespace(session_id=0, epoch=None, request_handle=request_handle)
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.session_mgr = SimpleNamespace(remove=lambda session: None)
    engine.tokenizer = tokenizer
    engine.num_spec_token = 0
    engine.safe_run = safe_run
    engine.request_logger = SimpleNamespace(log_response=lambda *args: None)
    config = GenerationConfig(max_new_tokens=3, logprobs=0, logprob_start_len=17)
    if pd != 'local':
        config.migration_request = SimpleNamespace(handoff=object() if pd == 'handoff' else None)
    request = PreprocessedRequest(session=session, inputs={'input_ids': prompt}, input_token_len=len(prompt),
                                  gen_config=config, adapter_name=None)

    async def run():
        return [chunk async for chunk in engine.generate(request)]

    out = asyncio.run(run())
    assert prompt == list(b'Z' * 1024)
    assert contexts[0] == (16 if pd == 'handoff' else 1024)
    assert updates[-1][1].pd_import == (pd != 'local')
    assert all(chunk.input_token_len == 1024 for chunk in out)
    assert [chunk.generate_token_len for chunk in out] == [1, 3, 3]
    assert ''.join(chunk.response for chunk in out) == 'ABC'
    assert [n for chunk in out for n in chunk.token_ids] == [65, 66, 67]
    assert all(chunk.logprob_token_ids == prompt[18:] for chunk in out)
    assert out[-1].finish_reason == 'length'
