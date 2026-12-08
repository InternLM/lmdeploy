# Copyright (c) OpenMMLab. All rights reserved.
"""Chat logprobs report the text and bytes a token generates, not its
vocabulary spelling."""
import pytest
from tokenizers import AddedToken, Tokenizer, decoders
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from lmdeploy.serve.openai.chat_completions.logprobs import _create_chat_completion_logprobs


def _tokenizer(vocab, decoder, special):
    backend = Tokenizer(WordLevel({token: i for i, token in enumerate(vocab)}, unk_token=vocab[0]))
    backend.decoder = decoder
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_tokens([AddedToken(special, special=True)], special_tokens=True)
    return tokenizer, special


def _byte_level_tokenizer():
    # ' Hello 天气' as stored by a ByteLevel BPE vocabulary such as Qwen's or Llama 3's;
    # '天' (e5 a4 a9) is split across two tokens.
    return _tokenizer(['ĠHello', 'Ġå¤', '©', 'æ°Ķ'], decoders.ByteLevel(), '<|im_end|>')


def _sentencepiece_tokenizer():
    # ' Hello 天气' as stored by a SentencePiece vocabulary with byte fallback;
    # '气' (e6 b0 94) is emitted as three byte tokens.
    decoder = decoders.Sequence([
        decoders.Replace('▁', ' '),
        decoders.ByteFallback(),
        decoders.Fuse(),
        decoders.Strip(' ', 1, 0),
    ])
    return _tokenizer(['▁Hello', '▁', '天', '<0xE6>', '<0xB0>', '<0x94>'], decoder, '</s>')


@pytest.mark.parametrize('make_tokenizer, expected_tokens', [
    (_byte_level_tokenizer, [' Hello', ' \\xe5\\xa4', '\\xa9', '气', '<|im_end|>']),
    (_sentencepiece_tokenizer, [' Hello', ' ', '天', '\\xe6', '\\xb0', '\\x94', '</s>']),
])
def test_chat_logprobs_token_text_and_bytes(make_tokenizer, expected_tokens):
    tokenizer, special = make_tokenizer()
    token_ids = list(range(len(expected_tokens)))
    token_ids[-1] = tokenizer.convert_tokens_to_ids(special)

    logprobs = _create_chat_completion_logprobs(tokenizer, token_ids, [{i: -0.5} for i in token_ids])

    assert [row.token for row in logprobs.content] == expected_tokens
    # Concatenated bytes must reproduce the generated text exactly.
    generated = bytes(b for row in logprobs.content for b in row.bytes)
    assert generated.decode('utf-8') == f' Hello 天气{special}'


def test_chat_top_logprobs_use_token_text():
    tokenizer, _ = _byte_level_tokenizer()
    logprobs = _create_chat_completion_logprobs(tokenizer, [0], [{0: -0.1, 3: -2.0}])
    row = logprobs.content[0]
    assert (row.token, row.bytes) == (' Hello', list(b' Hello'))
    assert [(top.token, top.bytes) for top in row.top_logprobs] == [('气', list('气'.encode()))]
