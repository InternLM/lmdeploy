# Copyright (c) OpenMMLab. All rights reserved.
"""Logprobs construction helpers for the ``/v1/chat/completions`` endpoint."""
from __future__ import annotations

import json
import re
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from lmdeploy.serve.openai.protocol import ChatCompletionTokenLogprob, ChoiceLogprobs, TopLogprob
from lmdeploy.tokenizer import _byte_level_decoder

_SP_SPACE = '\u2581'
_SP_BYTE_TOKEN = re.compile(r'<0x([0-9A-Fa-f]{2})>')


@dataclass(frozen=True)
class _TokenDecoding:
    """How a vocabulary token maps back to the bytes it generates."""
    byte_level: bool = False
    metaspace: bool = False
    byte_fallback: bool = False
    added_tokens: frozenset[str] = frozenset()


_decoding_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _collect_decoder_info(spec: Any, info: dict[str, bool]) -> None:
    if isinstance(spec, list):
        for item in spec:
            _collect_decoder_info(item, info)
        return
    if not isinstance(spec, dict):
        return
    kind = spec.get('type')
    if kind == 'ByteLevel':
        info['byte_level'] = True
    elif kind == 'ByteFallback':
        info['byte_fallback'] = True
    elif kind == 'Metaspace':
        info['metaspace'] = True
    elif kind == 'Replace' and (spec.get('pattern') or {}).get('String') == _SP_SPACE:
        info['metaspace'] = True
    _collect_decoder_info(spec.get('decoders'), info)


def _get_token_decoding(tokenizer: PreTrainedTokenizerBase) -> _TokenDecoding:
    """Inspect the tokenizer decoder once and cache the result."""
    try:
        return _decoding_cache[tokenizer]
    except (KeyError, TypeError):
        pass

    info = {'byte_level': False, 'metaspace': False, 'byte_fallback': False}
    decoder = getattr(getattr(tokenizer, 'backend_tokenizer', None), 'decoder', None)
    if decoder is not None:
        try:
            _collect_decoder_info(json.loads(decoder.__getstate__()), info)
        except Exception:
            pass
    elif getattr(tokenizer, 'sp_model', None) is not None:
        # Slow SentencePiece tokenizers.
        info['metaspace'] = info['byte_fallback'] = True

    added_tokens: frozenset[str] = frozenset()
    get_added_vocab = getattr(tokenizer, 'get_added_vocab', None)
    if callable(get_added_vocab):
        try:
            added_tokens = frozenset(get_added_vocab())
        except Exception:
            pass

    decoding = _TokenDecoding(added_tokens=added_tokens, **info)
    try:
        _decoding_cache[tokenizer] = decoding
    except TypeError:
        pass  # Not weak-referenceable; recompute next time.
    return decoding


def _token_bytes(token: str, decoding: _TokenDecoding) -> bytes:
    """Return the bytes that a vocabulary token contributes to the output.

    ``convert_ids_to_tokens`` returns the vocabulary entry, which is an
    encoded form for most tokenizers: ByteLevel BPE maps each byte to a
    printable character (``' Hello'`` is stored as ``'ĠHello'``), and
    SentencePiece stores spaces as ``'▁'`` and raw bytes as ``'<0xE6>'``.
    """
    if token in decoding.added_tokens:
        return token.encode()
    if decoding.byte_level:
        byte_decoder = _byte_level_decoder()
        try:
            return bytes(byte_decoder[char] for char in token)
        except KeyError:
            return token.encode()
    if decoding.byte_fallback:
        match = _SP_BYTE_TOKEN.fullmatch(token)
        if match is not None:
            return bytes([int(match.group(1), 16)])
    if decoding.metaspace:
        return token.replace(_SP_SPACE, ' ').encode()
    return token.encode()


def _create_chat_completion_logprobs(tokenizer: PreTrainedTokenizerBase,
                                     token_ids: list[int] | None = None,
                                     logprobs: list[dict[int, float]]
                                     | None = None):
    """Create openai LogProbs for chat.completion.

    Args:
        tokenizer (PreTrainedTokenizerBase): tokenizer.
        token_ids (list[int]): output token ids.
        logprobs (list[dict[int, float]]): the top logprobs for each output
            position.
    Returns:
        ChoiceLogprobs: logprob result.
    """
    if token_ids is None or logprobs is None:
        return None

    decoding = _get_token_decoding(tokenizer)
    content: list[ChatCompletionTokenLogprob] = []
    for token_id, tops in zip(token_ids, logprobs):
        item = ChatCompletionTokenLogprob(token='',
                                          bytes=[],
                                          logprob=0.0,
                                          top_logprobs=[])
        for top_id, prob in tops.items():
            token = tokenizer.convert_ids_to_tokens(top_id)
            if token is None:
                # The LM head can contain padded IDs outside the tokenizer.
                token = f'token_id:{top_id}'
                _bytes = None
            elif isinstance(token, bytes):
                _bytes = list(token)
                token = token.decode('utf-8', errors='backslashreplace')
            else:
                raw = _token_bytes(token, decoding)
                _bytes = list(raw)
                token = raw.decode('utf-8', errors='backslashreplace')
            if top_id == token_id:
                item.token = token
                item.bytes = _bytes
                item.logprob = prob
            else:
                item.top_logprobs.append(
                    TopLogprob(token=token, bytes=_bytes, logprob=prob))
        content.append(item)
    return ChoiceLogprobs(content=content)


def _create_output_token_logprobs(token_ids: list[int] | None = None,
                                  logprobs: list[dict[int, float]]
                                  | None = None):
    """Create raw (logprob, token_id) pairs for output tokens."""
    if token_ids is None or logprobs is None:
        return None

    output_token_logprobs = []
    for tok, tok_logprobs in zip(token_ids, logprobs):
        output_token_logprobs.append((tok_logprobs[tok], tok))
    return output_token_logprobs or None
