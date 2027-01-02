# Copyright (c) OpenMMLab. All rights reserved.
import logging
from typing import Any

import torch
import xgrammar as xgr
from transformers import PreTrainedTokenizerBase

from lmdeploy._guided_decoding import compile_response_format, get_interns1_encoded_vocab

logger = logging.getLogger('lmdeploy')


class GuidedDecodingManager:

    def __init__(self, tokenizer: PreTrainedTokenizerBase, vocab_size: int | None,
                 stop_token_ids: list[int] | None = None):
        if vocab_size is None:
            vocab_size = tokenizer.vocab_size

        # vocab_size must include all token IDs the model can produce (EOS, special tokens).
        # Some models have vocab_size < len(tokenizer), causing EOS to be out of bitmask range.
        tokenizer_vocab_len = len(tokenizer)
        if tokenizer_vocab_len > vocab_size:
            logger.info(f'GuidedDecodingManager: expanding vocab_size from {vocab_size} '
                        f'to {tokenizer_vocab_len}')
            vocab_size = tokenizer_vocab_len

        # Model EOS tokens can include tool-turn ends but omit the tokenizer EOS.
        # Explicit stop IDs override XGrammar's tokenizer detection, so keep both.
        if stop_token_ids is not None and tokenizer.eos_token_id is not None:
            stop_token_ids = list(dict.fromkeys([*stop_token_ids, tokenizer.eos_token_id]))
        if type(tokenizer).__name__ == 'InternS1Tokenizer':
            tokenizer_info = xgr.TokenizerInfo(
                get_interns1_encoded_vocab(tokenizer, vocab_size),
                vocab_type=xgr.VocabType.RAW,
                vocab_size=vocab_size,
                stop_token_ids=stop_token_ids if stop_token_ids is not None else [tokenizer.eos_token_id],
            )
        else:
            tokenizer_info = xgr.TokenizerInfo.from_huggingface(
                tokenizer, vocab_size=vocab_size, stop_token_ids=stop_token_ids)
        self.tokenizer_info = tokenizer_info
        self.tokenizer = tokenizer
        self.compiler = xgr.GrammarCompiler(tokenizer_info)
        self.vocab_size = vocab_size
        self.processors: dict[int, dict[int, xgr.GrammarMatcher]] = {}

    def get_processors(self, session_ctx: list[dict[str, Any]],
                       response_formats: tuple[dict]) -> dict[int, xgr.GrammarMatcher]:
        """Get or create matchers for the guided rows in a sampling batch."""
        processors = {}
        for i, _format in enumerate(response_formats):
            if isinstance(_format, dict) and _format.get('type', 'text') != 'text':
                session_id = session_ctx[i]['session_id']
                seq_id = session_ctx[i]['seq_id']
                extra = {}
                initial_ids = session_ctx[i].get('initial_token_ids')
                if initial_ids:
                    extra['initial_token_ids'] = tuple(initial_ids)
                elif session_ctx[i].get('initial_token_id') is not None:
                    extra['initial_token_id'] = session_ctx[i]['initial_token_id']
                processors[i] = self.get_or_create_processor(session_id, seq_id, _format, **extra)

        return processors

    def get_or_create_processor(self, session_id: int, seq_id: int,
                                response_format: dict[str, Any], *,
                                initial_token_id: int | None = None,
                                initial_token_ids: tuple[int, ...] = ()) -> xgr.GrammarMatcher:
        """Return an existing matcher or create one with its initial output.

        ``initial_token_ids`` are accepted only on creation, before caching the matcher. Existing matchers ignore
        them and retain their accepted output state across preemptions. Rejected initial tokens raise without
        caching a matcher.
        """
        if session_id in self.processors:
            session_dict = self.processors[session_id]
            if seq_id in session_dict:
                processor = session_dict[seq_id]
                return processor

        compiled = compile_response_format(
            self.compiler, response_format, tokenizer_info=self.tokenizer_info, tokenizer=self.tokenizer)

        processor = xgr.GrammarMatcher(compiled)
        # An imported or resumed request may start with already accepted output
        # tokens; fast-forward the new matcher over them once. Later preemptions
        # keep its already accepted output state.
        tokens = tuple(initial_token_ids)
        if initial_token_id is not None:
            tokens = (*tokens, initial_token_id)
        for token_id in tokens:
            if not processor.accept_token(int(token_id), debug_print=False):
                raise ValueError(f'Initial output token {token_id} does not match the grammar.')
        self.processors.setdefault(session_id, {})[seq_id] = processor
        logger.info(f'create guided processor for session_id={session_id}, seq_id={seq_id}, and '
                    f'total_processors={len(self.processors)}')
        return processor

    def remove_processor(self, session_id: int):
        if session_id in self.processors:
            del self.processors[session_id]
            logger.info(
                f'delete guided processor for session_id={session_id}, and total_processors={len(self.processors)}')

    def allocate_batched_bitmap(self, batch_size: int) -> torch.Tensor:
        return xgr.allocate_token_bitmask(batch_size, self.vocab_size)

    def fill_bitmap(self, processor: xgr.GrammarMatcher, guided_bitmask: torch.Tensor, index: int) -> None:
        processor.fill_next_token_bitmask(guided_bitmask, index)

    def accept_token(self, processor: xgr.GrammarMatcher, token: int) -> None:
        processor.accept_token(token, debug_print=False)

    def is_terminated(self, processor: xgr.GrammarMatcher) -> bool:
        return processor.is_terminated()

    def apply_batched_bitmap(self, logits: torch.Tensor, guided_bitmask: torch.Tensor) -> None:
        device = logits.device
        dtype = logits.dtype

        if device.type in {'cpu', 'cuda'}:
            xgr.apply_token_bitmask_inplace(logits, guided_bitmask.to(device))
        else:
            cpu_logits = logits.cpu().float()
            cpu_mask = guided_bitmask.cpu()
            xgr.apply_token_bitmask_inplace(cpu_logits, cpu_mask)
            logits.copy_(cpu_logits.to(device, dtype))

    def clear(self) -> None:
        self.processors.clear()
        logger.info(f'clear guided processors, total_processors={len(self.processors)}')
