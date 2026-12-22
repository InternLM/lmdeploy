# Copyright (c) OpenMMLab. All rights reserved.
import codecs
import json
import os.path as osp
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache, partial

from lmdeploy.utils import get_logger

# this file will be copied to triton server, make sure all
# importing are starting from the package root lmdeploy


@lru_cache(maxsize=1)
def _byte_level_decoder() -> dict[str, int]:
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    return {char: byte for byte, char in bytes_to_unicode().items()}


def _incomplete_utf8_chars(tokens: list[str]) -> int:
    """Count replacement characters produced by finalizing the pending
    ByteLevel bytes."""
    decoder = _byte_level_decoder()
    tail = b''
    for token in reversed(tokens):
        try:
            raw = bytes(decoder[c] for c in token)
        except KeyError:
            # ByteLevel decodes an unmapped (e.g. added) token as its literal UTF-8 bytes.
            raw = token.encode()
        tail = raw[-3:] + tail
        if len(tail) >= 3:
            break
    _, consumed = codecs.utf_8_decode(tail, 'replace', False)
    return len(tail[consumed:].decode('utf-8', errors='replace'))


@dataclass
class DetokenizeState:
    """A state collection for incremental detokenization.

    Args:
        ids_offset: offset to all input ids. In LMDeploy, the output
            ids length is not one by one. It could be random by random.
        prev_tokens: for incrementally decoding.
            Default to None, which means the first round.
        prefix_offset: the start index of tokens to be converted to
            string (prev + new tokens). Default to 0 for the first round.
        read_offset: the end index of tokens to be converted to
            string (prev token). Default to 0 for the first round.
    """
    ids_offset: int = 0
    prev_tokens: list[str] | None = None
    prefix_offset: int = 0
    read_offset: int = 0
    # Number of characters already emitted from the uncommitted ByteLevel tokens.
    # None selects the usual whole-token detokenization.
    emitted_prefix_chars: int | None = None

    def as_tuple(self) -> tuple:
        """Return a tuple of states."""
        return (self.ids_offset, self.prev_tokens, self.prefix_offset, self.read_offset)


class HuggingFaceTokenizer:
    """A wrapper of transformers' AutoTokenizer.

    Args:
        model_dir: the directory of the tokenizer model.
    """
    _cached_added_len: int = -1
    _cached_added_vocab: dict[str, int] = {}
    _cached_special_tokens_set: set[str] = set()
    _cached_special_ids_set: set[int] = set()
    _cached_tok_bytes: dict[str, bytes] | None = None
    _cached_utf8_tokens: dict[int, tuple[str, str]] | None = None

    def __init__(self, model_dir: str, trust_remote_code: bool = False):
        self._check_transformers_version(model_dir, trust_remote_code=trust_remote_code)
        from transformers import AutoTokenizer
        self.logger = get_logger('lmdeploy')
        self.model = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
        self._prefix_space_tokens = None

        if self.model.eos_token_id is None:
            generation_config_file = osp.join(model_dir, 'generation_config.json')
            if osp.exists(generation_config_file):
                with open(generation_config_file) as f:
                    cfg = json.load(f)
                    self.model.eos_token_id = cfg['eos_token_id']
            elif hasattr(self.model, 'eod_id'):  # Qwen remote
                self.model.eos_token_id = self.model.eod_id

        # for stop words
        self._vocab_size_with_added: int = None
        self._maybe_decode_bytes: bool = None
        # TODO maybe lack a constant.py
        self._indexes_tokens_deque = deque(maxlen=10)
        self.max_indexes_num = 5
        self.token2id = {}
        self._cached_added_len: int = -1
        self._cached_added_vocab: dict[str, int] = {}
        self._cached_special_tokens_set: set[str] = set()
        self._cached_special_ids_set: set[int] = set()
        self._cached_tok_bytes: dict[str, bytes] = {}

    def _check_transformers_version(self, model_dir: str, trust_remote_code: bool = False):
        import transformers
        from packaging import version

        from lmdeploy.archs import get_model_arch

        logger = get_logger('lmdeploy')

        current_transformers_version = version.parse(transformers.__version__)
        cfg = get_model_arch(model_dir, trust_remote_code=trust_remote_code)[1]
        cfg_ver = getattr(cfg, 'transformers_version', None)
        if cfg_ver is None:
            llm_config = getattr(cfg, 'llm_config', None)
            if llm_config:
                cfg_ver = getattr(llm_config, 'transformers_version', None)
        if cfg_ver is None:
            return
        required_transformers_version = version.parse(cfg_ver)
        if current_transformers_version < required_transformers_version:
            logger.warning(
                f'The current version of `transformers` is transformers=={current_transformers_version}, '  # noqa: E501
                f'which is lower than the required version transformers=={required_transformers_version}. '  # noqa: E501
                'Please upgrade to the required version.')

    def get_vocab(self):
        """Get vocab."""
        return self.model.get_vocab()

    @property
    def vocab_size(self):
        """Vocabulary size."""
        return self.model.vocab_size

    @property
    def vocab_size_with_added(self):
        """Vocabulary size with added vocab."""
        if self._vocab_size_with_added is not None:
            return self._vocab_size_with_added
        self._vocab_size_with_added = len(self.model.get_vocab())
        return self._vocab_size_with_added

    @property
    def bos_token_id(self):
        """Begin of the sentence token id."""
        return self.model.bos_token_id

    @property
    def eos_token_id(self):
        """End of the sentence token id."""
        return self.model.eos_token_id

    @property
    def prefix_space_tokens(self):
        """Tokens without prefix space."""
        if self._prefix_space_tokens is None:
            vocab = self.model.convert_ids_to_tokens(list(range(self.vocab_size)))
            self._prefix_space_tokens = {
                i
                for i, tok in enumerate(vocab) if tok.startswith('▁' if isinstance(tok, str) else b' ')
            }
        return self._prefix_space_tokens

    def _maybe_add_prefix_space(self, tokens: list[int], decoded: str):
        """Maybe add prefix space for incremental decoding."""
        if len(tokens) and not decoded.startswith(' ') and\
                tokens[0] in self.prefix_space_tokens:
            return ' ' + decoded
        else:
            return decoded

    @property
    def maybe_decode_bytes(self):
        """Check if self.model.convert_ids_to_tokens return not a str value."""
        if self._maybe_decode_bytes is None:
            self._maybe_decode_bytes = False
            vocab = self.model.convert_ids_to_tokens(list(range(self.vocab_size)))
            for tok in vocab:
                if not isinstance(tok, str):
                    self._maybe_decode_bytes = True
                    break
        return self._maybe_decode_bytes

    def indexes_containing_token(self, token: str):
        """Return all the possible indexes, whose decoding output may contain
        the input token."""
        # traversing vocab is time consuming, can not be accelerated with
        # multi threads (computation) or multi process (can't pickle tokenizer)
        # so, we maintain latest 10 stop words and return directly if matched
        for _token, _indexes in self._indexes_tokens_deque:
            if token == _token:
                return _indexes

        if self.token2id == {}:
            # decode is slower than convert_ids_to_tokens
            if self.maybe_decode_bytes:
                for i in range(self.vocab_size):
                    try:
                        self.token2id[self.model.decode(i)] = i
                    except:  # noqa: E722
                        # some tokens just can't be decoded by `decode`
                        pass
            else:
                self.token2id = {self.model.convert_ids_to_tokens(i): i for i in range(self.vocab_size)}
        if token == ' ':  # ' ' is special
            token = '▁'
        indexes = [i for _token, i in self.token2id.items() if token in _token]
        if len(indexes) > self.max_indexes_num:
            # multiple id decode to same token
            indexes = [i for i in indexes if self.decode([i]) == token]
            indexes = indexes[:self.max_indexes_num]
            self.logger.warning(f'There are too many(>{self.max_indexes_num}) possible '
                                f'indexes may decoding {token}, we will use {indexes} only')
        # there might be token id that exceeds self.vocab_size
        if len(indexes) == 0:
            indexes = self.encode(token, False)
            if len(indexes) != 1:
                self.logger.warning(f'The token {token}, its length of indexes {indexes} is '
                                    'not 1. Currently, it can not be used as stop words')
                indexes = []
        self._indexes_tokens_deque.append((token, indexes))
        return indexes

    def encode(self, s: str, add_bos: bool = True, add_special_tokens: bool = True, **kwargs):
        """Tokenize a prompt.

        Args:
            s: a prompt.
            add_bos: Whether to add ``bos`` token id when encoding the prompt.
            add_special_tokens: Whether or not to add special tokens
                when encoding the prompt.

        Returns:
            list[int]: token ids.
        """
        encoded = self.model.encode(s, add_special_tokens=add_special_tokens, **kwargs)
        if not add_bos:
            # in the middle of a session
            if len(encoded) and encoded[0] == self.bos_token_id:
                encoded = encoded[1:]
        return encoded

    def decode(self, t: Sequence[int], offset: int | None = None, skip_special_tokens: bool = True):
        """De-tokenize.

        Args:
            t: a list of token ids.
            offset: for incrementally decoding. Default to None, which
                means not applied.
            skip_special_tokens: Whether or not to remove special
                tokens in the decoding.

        Returns:
            str: text of decoding tokens.
        """
        t = t[offset:]
        out_string = self.model.decode(t, skip_special_tokens=skip_special_tokens)
        if offset:
            logger = get_logger('lmdeploy')
            logger.warning('For incrementally detokenization, please try '
                           'detokenize_incrementally function instead.')
            out_string = self._maybe_add_prefix_space(t, out_string)
        return out_string

    def _get_special_and_added(self, tokenizer):
        """Cache added_vocab and special token/id sets unless added_vocab changes."""
        added_vocab = tokenizer.get_added_vocab()
        n_added = len(added_vocab)
        if n_added != self._cached_added_len:
            self._cached_added_vocab = added_vocab
            self._cached_special_tokens_set = set(tokenizer.all_special_tokens)
            self._cached_special_ids_set = set(tokenizer.all_special_ids)
            self._cached_added_len = n_added
        return self._cached_added_vocab, self._cached_special_tokens_set, self._cached_special_ids_set

    @staticmethod
    def _convert_tokens_to_string_raw(tokenizer, tokens: list[str], tok_bytes_cache: dict[str, bytes]) -> str:
        """Convert non-added tokens to string, fast-pathing ByteLevel byte_decoder."""
        byte_decoder = getattr(tokenizer, 'byte_decoder', None)
        if (byte_decoder is not None and not getattr(tokenizer, 'is_fast', True)
                and hasattr(tokenizer, 'decoder')):
            try:
                if len(tokens) == 1:
                    t = tokens[0]
                    raw = tok_bytes_cache.get(t)
                    if raw is None:
                        raw = bytes(byte_decoder[c] for c in t)
                        tok_bytes_cache[t] = raw
                    return raw.decode('utf-8', 'replace')
                parts = []
                for t in tokens:
                    raw = tok_bytes_cache.get(t)
                    if raw is None:
                        raw = bytes(byte_decoder[c] for c in t)
                        tok_bytes_cache[t] = raw
                    parts.append(raw)
                return b''.join(parts).decode('utf-8', 'replace')
            except KeyError:
                pass
        return tokenizer.convert_tokens_to_string(tokens)

    @staticmethod
    def _convert_tokens_to_string_with_added_encoders(
        tokenizer,
        output_tokens: list[str],
        skip_special_tokens: bool,
        spaces_between_special_tokens: bool,
        added_vocab: dict[str, int] | None = None,
        all_special_tokens: set[str] | None = None,
        tok_bytes_cache: dict[str, bytes] | None = None,
    ) -> str:
        if not output_tokens:
            return ''
        if added_vocab is None:
            added_vocab = tokenizer.get_added_vocab()
        if tokenizer.is_fast or not added_vocab:
            return tokenizer.convert_tokens_to_string(output_tokens)
        if all_special_tokens is None:
            all_special_tokens = set(tokenizer.all_special_tokens)
        # Fast path when no token in output_tokens is special or added (99.9% of decode tokens).
        has_special_or_added = False
        for token in output_tokens:
            if token in added_vocab or (skip_special_tokens and token in all_special_tokens):
                has_special_or_added = True
                break
        if not has_special_or_added:
            if tok_bytes_cache is not None:
                return HuggingFaceTokenizer._convert_tokens_to_string_raw(tokenizer, output_tokens, tok_bytes_cache)
            return tokenizer.convert_tokens_to_string(output_tokens)
        # Adapted from
        # https://github.com/vllm-project/vllm/blob/v0.2.7/vllm/transformers_utils/tokenizer.py#L68-L99
        sub_texts = []
        current_sub_text = []
        for token in output_tokens:
            if skip_special_tokens and token in all_special_tokens:
                continue
            if token in added_vocab:
                if current_sub_text:
                    sub_text = (HuggingFaceTokenizer._convert_tokens_to_string_raw(
                        tokenizer, current_sub_text, tok_bytes_cache)
                        if tok_bytes_cache is not None
                        else tokenizer.convert_tokens_to_string(current_sub_text))
                    sub_texts.append(sub_text)
                    current_sub_text = []
                sub_texts.append(token)
            else:
                current_sub_text.append(token)
        if current_sub_text:
            sub_text = (HuggingFaceTokenizer._convert_tokens_to_string_raw(
                tokenizer, current_sub_text, tok_bytes_cache)
                if tok_bytes_cache is not None
                else tokenizer.convert_tokens_to_string(current_sub_text))
            sub_texts.append(sub_text)
        if spaces_between_special_tokens:
            return ' '.join(sub_texts)
        else:
            return ''.join(sub_texts)

    def _ids_to_tokens_fast(self, tokenizer, token_ids: Sequence[int], skip_special_tokens: bool,
                            special_ids_set: set[int]) -> list[str]:
        n = len(token_ids)
        if n == 0:
            return []
        if n == 1:
            tid = token_ids[0]
            if skip_special_tokens and tid in special_ids_set:
                return []
            decoder = getattr(tokenizer, 'decoder', None)
            added_decoder = getattr(tokenizer, 'added_tokens_decoder', None)
            if isinstance(decoder, dict) and (added_decoder is None or tid not in added_decoder):
                tok = decoder.get(tid)
                if tok is not None:
                    return [tok]
        tokens = tokenizer.convert_ids_to_tokens(token_ids, skip_special_tokens=skip_special_tokens)
        if not tokens:
            return []
        return [x for x in tokens if x is not None] if None in tokens else tokens

    # Based on
    # https://github.com/vllm-project/vllm/blob/v0.2.7/vllm/transformers_utils/tokenizer.py#L105-L165
    def detokenize_incrementally(self,
                                 all_input_ids: Sequence[int],
                                 state: DetokenizeState,
                                 skip_special_tokens: bool = True,
                                 spaces_between_special_tokens: bool = True):
        """Incrementally detokenize the input indexes.

        Args:
            all_input_ids: a list of token ids. Expected to be
                different sections of a long sequence.
            state: an instance of DetokenizeState. Consists
                of incrementally decoding states.
            skip_special_tokens: Whether or not to remove special tokens
                in the decoding. Default to be True.
            spaces_between_special_tokens: Whether or not to add spaces
                between special tokens. Default to be True.

        Returns:
            tuple[str, DetokenizeState]: decoding output string of the current
                round and the updated DetokenizeState.
        """
        tokenizer = self.model
        ids_offset, prev_tokens, prefix_offset, read_offset = state.as_tuple()
        added_vocab, special_tokens_set, special_ids_set = self._get_special_and_added(tokenizer)
        emitted = state.emitted_prefix_chars
        if (len(all_input_ids) == ids_offset + 1 and prev_tokens is not None
                and read_offset == len(prev_tokens) and not emitted):
            tid = all_input_ids[-1]
            utf8_cache = self._cached_utf8_tokens
            if utf8_cache is None:
                utf8_cache = {}
                self._cached_utf8_tokens = utf8_cache
            entry = utf8_cache.get(tid)
            if entry is None:
                byte_decoder = getattr(tokenizer, 'byte_decoder', None)
                decoder = getattr(tokenizer, 'decoder', None)
                added_decoder = getattr(tokenizer, 'added_tokens_decoder', None)
                if (byte_decoder is not None and not getattr(tokenizer, 'is_fast', True)
                        and isinstance(decoder, dict)
                        and (added_decoder is None or tid not in added_decoder)
                        and tid not in special_ids_set):
                    tok_str = decoder.get(tid)
                    if (tok_str is not None and tok_str not in added_vocab
                            and tok_str not in special_tokens_set):
                        try:
                            tok_bytes_cache = self._cached_tok_bytes
                            if tok_bytes_cache is None:
                                tok_bytes_cache = {}
                                self._cached_tok_bytes = tok_bytes_cache
                            raw = tok_bytes_cache.get(tok_str)
                            if raw is None:
                                raw = bytes(byte_decoder[c] for c in tok_str)
                                tok_bytes_cache[tok_str] = raw
                            if raw:
                                utf8_str = raw.decode('utf-8', 'strict')
                                if '�' not in utf8_str:
                                    entry = (tok_str, utf8_str)
                                    utf8_cache[tid] = entry
                        except (KeyError, UnicodeDecodeError):
                            pass
            if (entry is not None
                    and not (spaces_between_special_tokens and prev_tokens and prev_tokens[-1] in added_vocab)):
                tok_str, utf8_str = entry
                return utf8_str, DetokenizeState(ids_offset + 1, [tok_str], 0, 1, emitted)
        new_tokens = self._ids_to_tokens_fast(tokenizer, all_input_ids[ids_offset:], skip_special_tokens,
                                              special_ids_set)
        if prev_tokens is None:
            # Keep only a small suffix of the prompt before ids_offset (enough for
            # SentencePiece leading-space and multi-byte UTF-8 boundaries) instead of
            # detokenizing thousands of prompt tokens on the first generated token.
            if ids_offset <= 0:
                prev_tokens = []
            else:
                tail_start = max(0, ids_offset - 8)
                if skip_special_tokens and tail_start > 0:
                    non_special = 0
                    scan_limit = max(0, ids_offset - 64)
                    for idx in range(ids_offset - 1, scan_limit - 1, -1):
                        if all_input_ids[idx] not in special_ids_set:
                            non_special += 1
                            if non_special >= 2:
                                tail_start = min(tail_start, idx)
                                break
                    else:
                        tail_start = scan_limit
                prev_tokens = self._ids_to_tokens_fast(tokenizer, all_input_ids[tail_start:ids_offset],
                                                       skip_special_tokens, special_ids_set)
            read_offset = len(prev_tokens)
            prefix_offset = 0

        if prefix_offset > 0:
            del prev_tokens[:prefix_offset]
            read_offset -= prefix_offset
            prefix_offset = 0
        if new_tokens:
            prev_tokens.extend(new_tokens)

        tok_bytes_cache = self._cached_tok_bytes
        prefix_text = (self._convert_tokens_to_string_with_added_encoders(
            tokenizer,
            prev_tokens[:read_offset],
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
            added_vocab=added_vocab,
            all_special_tokens=special_tokens_set,
            tok_bytes_cache=tok_bytes_cache,
        ) if read_offset > 0 else '')
        if len(prev_tokens) == read_offset:
            new_text = prefix_text
        else:
            new_text = self._convert_tokens_to_string_with_added_encoders(
                tokenizer,
                prev_tokens,
                skip_special_tokens=skip_special_tokens,
                spaces_between_special_tokens=spaces_between_special_tokens,
                added_vocab=added_vocab,
                all_special_tokens=special_tokens_set,
                tok_bytes_cache=tok_bytes_cache,
            )

        emitted = state.emitted_prefix_chars
        start = len(prefix_text) + (emitted or 0)
        withheld = int(new_text.endswith('\ufffd'))
        if withheld and emitted is not None:
            withheld = _incomplete_utf8_chars(prev_tokens)
        if withheld and emitted is not None:
            # Release complete characters while leaving the undecided bytes for the next step.
            delta = new_text[start:-withheld]
            emitted += len(delta)
        elif not withheld and len(new_text) > len(prefix_text):
            delta = new_text[start:]
            prefix_offset = read_offset
            read_offset = len(prev_tokens)
            if emitted is not None:
                emitted = 0
        else:
            delta = ''

        if prefix_offset > 0:
            del prev_tokens[:prefix_offset]
            read_offset -= prefix_offset
            prefix_offset = 0

        return delta, DetokenizeState(len(all_input_ids), prev_tokens, prefix_offset, read_offset, emitted)

    def __call__(self, s: str | Sequence[str]):
        """Tokenize prompts.

        Args:
            s: prompts.

        Returns:
            list[int]: token ids.
        """
        add_special_tokens = False
        return self.model(s, add_special_tokens=add_special_tokens)


class ChatGLM4Tokenizer(HuggingFaceTokenizer):
    """Tokenizer of GLM4."""

    def __init__(self, model_path, trust_remote_code: bool = False):
        super().__init__(model_path, trust_remote_code=trust_remote_code)
        original_pad = self.model._pad

        def __pad(*args, **kwargs):
            if 'padding_side' in kwargs:
                kwargs.pop('padding_side')
            return original_pad(*args, **kwargs)

        # fix for transformers>4.45.0
        self.model._pad = __pad

    def encode(self, s: str, add_bos: bool = True, add_special_tokens: bool = True, **kwargs):
        """Tokenize a prompt."""
        # ChtGLM4Tokenizer hardcode `add_speical_tokens=False` when tokenizing
        # a prompt. Refer to https://huggingface.co/THUDM/glm-4-9b-chat/blob/main/tokenization_chatglm.py#L227 # noqa E501
        return super().encode(s, add_bos, add_special_tokens=False, **kwargs)


class ChatGLMTokenizer(HuggingFaceTokenizer):
    """Tokenizer of GLM2."""

    def __init__(self, model_path, trust_remote_code: bool = False):
        super().__init__(model_path, trust_remote_code=trust_remote_code)
        original_pad = self.model._pad

        def __pad(*args, **kwargs):
            if 'padding_side' in kwargs:
                kwargs.pop('padding_side')
            return original_pad(*args, **kwargs)

        # fix for transformers>4.45.0
        self.model._pad = __pad


class GptOssTokenizer(HuggingFaceTokenizer):
    """Tokenizer of GPT-OSS."""

    def __init__(self, model_dir: str, trust_remote_code: bool = False):
        super().__init__(model_dir, trust_remote_code=trust_remote_code)
        from openai_harmony import HarmonyEncodingName, Role, StreamableParser, load_harmony_encoding
        encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        self.role = Role.ASSISTANT
        self.parser = partial(StreamableParser, encoding, role=Role.ASSISTANT)

    def detokenize_incrementally(self,
                                 all_input_ids: Sequence[int],
                                 state: DetokenizeState,
                                 skip_special_tokens: bool = True,
                                 spaces_between_special_tokens: bool = True):
        if not hasattr(state, 'stream'):
            state.stream = self.parser()

        response = ''
        stream = state.stream
        for token_id in all_input_ids[state.ids_offset:]:
            stream.process(token_id)
            if stream.current_channel in ['final', 'analysis'] and stream.current_role == self.role:
                response += stream.last_content_delta or ''

        state.ids_offset = len(all_input_ids)
        return response, state


class Tokenizer:
    """Tokenize prompts or de-tokenize tokens into texts.

    Args:
        model_path: the path of the tokenizer model.
    """

    def __init__(self, model_path: str, trust_remote_code: bool = False):
        from lmdeploy.hf_configs import config_from_pretrained
        model_cfg = config_from_pretrained(model_path, trust_remote_code=trust_remote_code)
        is_gpt_oss = getattr(model_cfg, 'model_type', '') == 'gpt_oss'
        from transformers.models.auto.tokenization_auto import get_tokenizer_config
        tokenizer_config = get_tokenizer_config(model_path, trust_remote_code=trust_remote_code)
        config_tokenizer_class = tokenizer_config.get('tokenizer_class')
        if config_tokenizer_class == 'ChatGLM4Tokenizer':
            self.model = ChatGLM4Tokenizer(model_path, trust_remote_code=trust_remote_code)
        elif config_tokenizer_class == 'ChatGLMTokenizer':
            self.model = ChatGLMTokenizer(model_path, trust_remote_code=trust_remote_code)
        elif is_gpt_oss:
            self.model = GptOssTokenizer(model_path, trust_remote_code=trust_remote_code)
        else:
            self.model = HuggingFaceTokenizer(model_path, trust_remote_code=trust_remote_code)
        self.logger = get_logger('lmdeploy')

    @property
    def vocab_size(self):
        """Vocabulary size."""
        return self.model.vocab_size

    @property
    def bos_token_id(self):
        """Begin of the sentence token id."""
        return self.model.bos_token_id

    @property
    def eos_token_id(self):
        """End of the sentence token id."""
        return self.model.eos_token_id

    def get_vocab(self):
        """Get vocab."""
        return self.model.get_vocab()

    def encode(self, s: str, add_bos: bool = True, add_special_tokens: bool = True, **kwargs):
        """Tokenize a prompt.

        Args:
            s: a prompt.
            add_bos: Whether to add ``bos`` token id when encoding the prompt.
            add_special_tokens: Whether or not to add special tokens
                when encoding the prompt.

        Returns:
            list[int]: token ids.
        """
        encoded = self.model.encode(s, add_bos, add_special_tokens, **kwargs)
        if encoded[:2] == [self.bos_token_id] * 2:
            self.logger.warning(f'Detected duplicate bos token {self.bos_token_id} in prompt, '
                                'this will likely reduce response quality, one of them will be'
                                'removed')
            encoded = encoded[1:]
        return encoded

    def decode(
        self,
        t: Sequence[int],
        offset: int | None = None,
        skip_special_tokens: bool = True,
    ):
        """De-tokenize.

        Args:
            t: a list of token ids.
            offset: for incrementally decoding. Default to None, which
                means not applied.
            skip_special_tokens: Whether or not to remove special
                tokens in the decoding.

        Returns:
            str: text of decoding tokens.
        """
        return self.model.decode(t, offset, skip_special_tokens)

    def detokenize_incrementally(self,
                                 all_input_ids: Sequence[int],
                                 state: DetokenizeState,
                                 skip_special_tokens: bool = True,
                                 spaces_between_special_tokens: bool = True):
        """Incrementally detokenize the input indexes.

        Args:
            all_input_ids: a list of token ids. Expected to be
                different sections of a long sequence.
            state: an instance of DetokenizeState. Consists
                of incrementally decoding states.
            skip_special_tokens: Whether or not to remove special tokens
                in the decoding. Default to be True.
            spaces_between_special_tokens: Whether or not to add spaces
                between special tokens. Default to be True.

        Returns:
            tuple[str, DetokenizeState]: decoding output string of the current
                round and the updated DetokenizeState.
        """
        return self.model.detokenize_incrementally(all_input_ids,
                                                   state=state,
                                                   skip_special_tokens=skip_special_tokens,
                                                   spaces_between_special_tokens=spaces_between_special_tokens)

    def __call__(self, s: str | Sequence[str]):
        """Tokenize prompts.

        Args:
            s: prompts.

        Returns:
            list[int]: token ids.
        """
        return self.model(s)

    def indexes_containing_token(self, token):
        """Return all the possible indexes, whose decoding output may contain
        the input token."""
        encoded = self.encode(token, add_bos=False)
        if len(encoded) > 1:
            self.logger.warning(f'The token {token}, its length of indexes {encoded} is over '
                                'than 1. Currently, it can not be used as stop words')
            return []
        return self.model.indexes_containing_token(token)
