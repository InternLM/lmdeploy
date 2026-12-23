# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from http import HTTPStatus

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.core.pd import parse_pd_request, prefill_response
from lmdeploy.serve.observability.request_trace import trace_frame
from lmdeploy.serve.openai.endpoints.common import build_serving_generation_config, validate_request
from lmdeploy.serve.openai.errors import (
    create_error_response,
    create_request_error_response,
    request_error_payload,
)
from lmdeploy.serve.openai.protocol import (
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    CompletionResponseStreamChoice,
    CompletionStreamResponse,
    CompletionTokensDetails,
    LogProbs,
    PromptTokensDetails,
    UsageInfo,
)
from lmdeploy.serve.utils.request_cleanup import with_request_cleanup
from lmdeploy.serve.utils.server_utils import validate_json_request


class _ReasoningTokenCounter:
    """Count generated tokens inside the model reasoning tags.

    Mirrors the token-id accounting used by the chat response parser
    (``ResponseParser._update_reasoning_tokens``) so ``/v1/completions``
    reports the same ``reasoning_tokens`` semantics: the number of tokens
    between the configured reasoning parser open/close tag tokens.
    Counting state is seeded from the prompt token ids: a prompt that
    already ends inside the current turn's reasoning block starts in
    counting mode (the prompt tokens themselves are never counted),
    while reasoning tags mentioned in earlier turns - before the last
    special-token turn boundary, e.g. a literal ``<think>`` inside a
    user message - are not inherited. Otherwise counting starts at an
    explicit open tag, so a raw completion that never emits reasoning
    tags reports zero reasoning tokens.
    """

    def __init__(self, open_tag_id: int, close_tag_id: int,
                 boundary_ids: frozenset[int] = frozenset(),
                 prompt_token_ids: list[int] | None = None):
        self._open_tag_id = open_tag_id
        self._close_tag_id = close_tag_id
        self._counting = _ends_inside_reasoning(prompt_token_ids, open_tag_id, close_tag_id,
                                                boundary_ids)
        self.reasoning_tokens = 0

    def update(self, token_ids: list[int] | None) -> None:
        for token_id in token_ids or []:
            if token_id == self._open_tag_id:
                self._counting = True
            elif token_id == self._close_tag_id:
                self._counting = False
            elif self._counting:
                self.reasoning_tokens += 1


def _resolve_reasoning_tags(server_context) -> tuple[int, int, frozenset[int]] | None:
    """Resolve reasoning tag token ids from the configured reasoning parser.

    The two tags are looked up directly: copying the whole vocabulary
    with ``get_vocab()`` costs >100 ms per request on large-vocab
    tokenizers. Returns ``None`` when no reasoning parser is configured
    or either tag is not a single vocabulary token (reasoning usage is
    then left unreported, matching the previous behavior).

    Also returns the tokenizer's special-token ids as turn boundaries:
    chat templates delimit turns with special tokens (``<|im_start|>``,
    ``<|assistant|>``, ...), so reasoning tags inside earlier turns are
    not inherited by the current continuation.
    """
    parser_cls = getattr(server_context, 'response_parser_cls', None)
    if parser_cls is None:
        return None
    reasoning_cls = getattr(parser_cls, 'reasoning_parser_cls', None)
    tokenizer = getattr(parser_cls, 'tokenizer', None)
    if reasoning_cls is None or tokenizer is None:
        return None
    tag_ids = tokenizer.convert_tokens_to_ids(
        [reasoning_cls.get_reasoning_open_tag(), reasoning_cls.get_reasoning_close_tag()])
    # A tag missing from the vocabulary resolves to None (tokenizers
    # without an unk token) or to the unk fallback id; either way it is
    # not a single vocabulary token and must not be counted.
    unk_token_id = getattr(tokenizer, 'unk_token_id', None)
    if any(tag_id is None or tag_id == unk_token_id for tag_id in tag_ids):
        return None
    boundary_ids = frozenset(getattr(tokenizer, 'all_special_ids', None) or ()) - set(tag_ids)
    return tag_ids[0], tag_ids[1], boundary_ids


def _ends_inside_reasoning(token_ids: list[int] | None, open_tag_id: int,
                           close_tag_id: int,
                           boundary_ids: frozenset[int] = frozenset()) -> bool:
    """Whether a token sequence ends inside an open reasoning block.

    Decided by the last reasoning tag token before any turn boundary: a
    tag mentioned in an earlier turn (behind a special-token turn
    boundary such as ``<|im_start|>``) does not put the current
    continuation inside a reasoning block.
    """
    for token_id in reversed(token_ids or []):
        if token_id == open_tag_id:
            return True
        if token_id == close_tag_id or token_id in boundary_ids:
            return False
    return False


def _get_prompt_token_ids(prepared_request) -> list[int] | None:
    """Prompt token ids of a prepared request, when available."""
    inputs = getattr(prepared_request, 'inputs', None)
    if isinstance(inputs, dict):
        return inputs.get('input_ids')
    return getattr(inputs, 'input_ids', None)


def _build_reasoning_counters(reasoning_tags, prepared_requests):
    """Create one reasoning counter per prepared request, or ``None``.

    Each counter is seeded from its prompt's reasoning state - tags in
    earlier turns excluded - so prompts that already end inside the
    current turn's reasoning block are counted correctly.
    """
    if reasoning_tags is None:
        return None
    open_tag_id, close_tag_id, boundary_ids = reasoning_tags
    return [
        _ReasoningTokenCounter(open_tag_id, close_tag_id, boundary_ids,
                               prompt_token_ids=_get_prompt_token_ids(prepared_request))
        for prepared_request in prepared_requests
    ]


def _is_token_ids(value: object) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(tok, int) and not isinstance(tok, bool) for tok in value))


def _normalize_prompts(prompt) -> tuple[list[str | list[int]], bool]:
    if isinstance(prompt, str) or _is_token_ids(prompt):
        return [prompt], True
    if isinstance(prompt, list) and prompt and (
            all(isinstance(item, str) for item in prompt)
            or all(_is_token_ids(item) for item in prompt)):
        return prompt, False
    return [], False


def check_request(request: CompletionRequest, server_context) -> str:
    engine_config = server_context.engine_config
    session_manager = server_context.session_manager
    try:
        # Check logprobs settings
        logprobs_mode = engine_config.logprobs_mode
        logprobs = request.logprobs or 0
        if logprobs > 0 and logprobs_mode is None:
            return f'logprobs({logprobs}) requested but not enabled logprobs_mode in engine configuration.'
        if logprobs_mode is not None and logprobs < 0:
            return 'logprobs must be non-negative when logprobs_mode is enabled in engine configuration.'
    except AttributeError:
        pass

    if not _normalize_prompts(request.prompt)[0]:
        return ('The prompt must be a str, a non-empty list[str], '
                'a non-empty list[int], or a non-empty list[list[int]].')

    if session_manager.has(request.session_id):
        return f'The session_id {request.session_id!r} is occupied.'

    # check sampling settings
    if request.n <= 0:
        return f'The n {request.n!r} must be a positive int.'
    if request.top_p is not None and not (0 < request.top_p <= 1):
        return f'The top_p {request.top_p!r} must be in (0, 1].'
    if request.top_k is not None and request.top_k < -1:
        return f'The top_k {request.top_k!r} must be -1, 0, or a positive integer.'
    if request.temperature is not None and not (0 <= request.temperature <= 2):
        return f'The temperature {request.temperature!r} must be in [0, 2]'

    return ''


def register(router: APIRouter, server_context) -> None:

    @router.post('/v1/completions',
                 dependencies=[Depends(validate_json_request)])
    async def completions_v1(request: CompletionRequest,
                             raw_request: Request = None):
        """Completion API similar to OpenAI's API.

        Go to https://platform.openai.com/docs/api-reference/completions/create
        for the API specification.

        The request should be a JSON object with the following fields:

        - **model** (str): model name. Available from /v1/models.
        - **prompt** (str): the input prompt.
        - **suffix** (str): The suffix that comes after a completion of inserted text.
        - **max_completion_tokens** (int | None): output token nums. Default to None.
        - **max_tokens** (int | None): output token nums. Default to 16.
          Deprecated: Use max_completion_tokens instead.
        - **temperature** (float): to modulate the next token probability
        - **top_p** (float): If set to float < 1, only the smallest set of most
          probable tokens with probabilities that add up to top_p or higher
          are kept for generation.
        - **n** (int): How many chat completion choices to generate for each input
          message. **Only support one here**.
        - **stream**: whether to stream the results or not. Default to false.
        - **stream_options**: Options for streaming response. Only set this when you
          set stream: true.
        - **repetition_penalty** (float): The parameter for repetition penalty.
          1.0 means no penalty
        - **user** (str): A unique identifier representing your end-user.
        - **stop** (str | list[str] | None): To stop generating further
          tokens. Only accept stop words that's encoded to one token idex.

        Additional arguments supported by LMDeploy:

        - **ignore_eos** (bool): indicator for ignoring eos
        - **skip_special_tokens** (bool): Whether or not to remove special tokens
          in the decoding. Default to be True.
        - **spaces_between_special_tokens** (bool): Whether or not to add spaces
          around special tokens. The behavior of Fast tokenizers is to have
          this to False. This is setup to True in slow tokenizers.
        - **top_k** (int): The number of the highest probability vocabulary
          tokens to keep for top-k-filtering
        - **min_p** (float): Minimum token probability, which will be scaled by the
          probability of the most likely token. It must be a value between
          0 and 1. Typical values are in the 0.01-0.2 range, comparably
          selective as setting `top_p` in the 0.99-0.8 range (use the
          opposite of normal `top_p` values)
        - **repetition_ngram_size** (int): N-gram length for repetition early stop
          (PyTorch engine). ``0`` disables.
        - **repetition_ngram_threshold** (int): How many times that n-gram must
          repeat to trigger early stop. ``0`` disables.

        Currently we do not support the following features:

        - **logprobs** (not supported yet)
        - **presence_penalty** (replaced with repetition_penalty)
        - **frequency_penalty** (replaced with repetition_penalty)
        """
        error_check_ret = validate_request(request, server_context,
                                           check_request)
        if error_check_ret is not None:
            return error_check_ret
        request.prompt, use_request_session = _normalize_prompts(request.prompt)
        json_request = await raw_request.json()
        try:
            pd_options = parse_pd_request(json_request, server_context.async_engine, allow_legacy=True)
        except RequestError as error:
            return create_request_error_response(error)
        migration_request = pd_options['migration_request']
        with_cache = pd_options['with_cache']
        pd_prefill = pd_options['pd_prefill']
        if (pd_prefill or migration_request) and (request.n != 1 or
                isinstance(request.prompt, list) and len(request.prompt) != 1):
            return create_error_response(HTTPStatus.BAD_REQUEST,
                                         'PD requests require one prompt and n=1.')
        input_ids = None
        if migration_request is not None and migration_request.handoff is not None:
            input_ids = migration_request.prompt_token_ids
            migration_request.prompt_token_ids = None

        model_name = request.model
        adapter_name = None
        if model_name != server_context.async_engine.model_name:
            adapter_name = model_name  # got a adapter name
        request_id = str(request.session_id)
        created_time = int(time.time())
        sessions = ([server_context.create_session(request.session_id)] if use_request_session
                    else [server_context.create_session() for _ in request.prompt])
        if isinstance(request.stop, str):
            request.stop = [request.stop]

        gen_config = build_serving_generation_config(
            request,
            server_context,
            stop_words=request.stop,
            random_seed=request.seed,
            **pd_options,
        )
        prepared_requests = await asyncio.gather(*[
            server_context.async_engine.preprocess(prompt if input_ids is None and isinstance(prompt, str) else None,
                                                   session,
                                                   input_ids=(prompt if input_ids is None and isinstance(prompt, list)
                                                              else input_ids),
                                                   gen_config=gen_config,
                                                   do_preprocess=False,
                                                   adapter_name=adapter_name,
                                                   trace_model=model_name,
                                                   trace_prompt_index=prompt_index)
            for prompt_index, (prompt, session) in enumerate(zip(request.prompt, sessions))
        ], return_exceptions=True)
        preprocess_error = next((result for result in prepared_requests if isinstance(result, BaseException)), None)
        if preprocess_error is not None:
            for result in prepared_requests:
                if not isinstance(result, BaseException):
                    result.inputs.clear()
            for session in sessions:
                server_context.session_manager.remove(session)
            if isinstance(preprocess_error, asyncio.CancelledError):
                raise preprocess_error
            if not isinstance(preprocess_error, RequestError):
                preprocess_error = RequestError(ErrorCode.INTERNAL_ERROR)
            return create_request_error_response(preprocess_error)
        generators = [
            server_context.async_engine.generate(prepared_request, stream_response=True)
            for prepared_request in prepared_requests
        ]

        if pd_prefill:
            prepared = prepared_requests[0]
            prompt_ids = list(prepared.inputs['input_ids'])
            handoff = None
            try:
                async with aclosing(with_request_cleanup(
                        generators[0], generators, sessions, server_context.session_manager)) as generator:
                    async for result in generator:
                        if await raw_request.is_disconnected():
                            await sessions[0].async_abort()
                            raise RequestError(ErrorCode.REQUEST_CANCELLED, 'Client disconnected')
                        if result.pd_handoff is not None:
                            handoff = result.pd_handoff
                return prefill_response(handoff, prompt_ids)
            except RequestError as error:
                return create_request_error_response(error)

        include_usage = bool(request.stream_options
                             and request.stream_options.include_usage)

        def create_stream_response_json(
                index: int,
                text: str,
                finish_reason: str | None = None,
                logprobs: LogProbs | None = None) -> dict:
            choice_data = CompletionResponseStreamChoice(
                index=index,
                text=text,
                finish_reason=finish_reason,
                logprobs=logprobs)
            response = CompletionStreamResponse(
                id=request_id,
                created=created_time,
                model=model_name,
                choices=[choice_data],
                usage=None,
            )
            response_json = response.model_dump(mode='json', exclude_none=True)
            if include_usage:
                response_json['usage'] = None
            return response_json

        def create_stream_usage_response_json(usage: UsageInfo) -> dict:
            response = CompletionStreamResponse(
                id=request_id,
                created=created_time,
                model=model_name,
                choices=[],
                usage=usage,
            )
            return response.model_dump(mode='json', exclude_none=True)

        async def completion_stream_generator() -> AsyncGenerator[str, None]:
            # First chunk with role
            final_usage = UsageInfo() if include_usage else None
            cached_tokens = 0
            # reasoning accounting is per-chunk work; skip it entirely
            # for streams that will not report usage
            counters = None if final_usage is None else _build_reasoning_counters(
                _resolve_reasoning_tags(server_context), prepared_requests)
            try:
                for gen_index, generator in enumerate(generators):
                    async for res in generator:
                        if counters is not None:
                            counters[gen_index].update(res.token_ids)
                        logprobs = None
                        if request.logprobs and res.logprobs:
                            raise ValueError('logprobs is removed')
                        if res.finish_reason and final_usage is not None:
                            final_res = res
                            total_tokens = sum([
                                final_res.input_token_len,
                                final_res.generate_token_len
                            ])
                            final_usage.prompt_tokens += final_res.input_token_len
                            final_usage.completion_tokens += final_res.generate_token_len
                            final_usage.total_tokens += total_tokens
                            cached_tokens += final_res.cached_tokens
                        response_json = create_stream_response_json(
                            index=gen_index,
                            text=res.response,
                            finish_reason=res.finish_reason,
                            logprobs=logprobs)
                        if res.cache_block_ids is not None:
                            response_json['cache_session_id'] = sessions[gen_index].session_id
                            response_json['cache_block_ids'] = res.cache_block_ids
                            response_json['remote_token_ids'] = res.token_ids
                            response_json['pd_handoff'] = res.pd_handoff
                        yield trace_frame(f'data: {json.dumps(response_json, ensure_ascii=False)}\n\n', response_json)
            except RequestError as e:
                error_payload = {'error': request_error_payload(e)}
                yield trace_frame(f'data: {json.dumps(error_payload, ensure_ascii=False)}\n\n', error_payload)
                yield trace_frame('data: [DONE]\n\n', terminal=True)
                return
            if final_usage is not None:
                final_usage.prompt_tokens_details = PromptTokensDetails(cached_tokens=cached_tokens)
                if counters is not None:
                    final_usage.completion_tokens_details = CompletionTokensDetails(
                        reasoning_tokens=sum(counter.reasoning_tokens for counter in counters))
                usage_payload = create_stream_usage_response_json(final_usage)
                yield trace_frame(f'data: {json.dumps(usage_payload, ensure_ascii=False)}\n\n')
            yield trace_frame('data: [DONE]\n\n', terminal=True)

        # Streaming response
        if request.stream:
            stream_generator = with_request_cleanup(
                completion_stream_generator(), generators, sessions,
                server_context.session_manager)
            return StreamingResponse(stream_generator,
                                     media_type='text/event-stream')

        # Non-streaming response
        usage = UsageInfo()
        cached_tokens = 0
        choices = [None] * len(generators)
        cache_block_ids = []
        remote_token_ids = []
        pd_handoff = None
        counters = _build_reasoning_counters(_resolve_reasoning_tags(server_context),
                                             prepared_requests)

        async def _inner_call(i, generator, session, counter=None):
            nonlocal cache_block_ids, remote_token_ids, cached_tokens, pd_handoff
            final_logprobs = []
            final_token_ids = []
            final_res = None
            text = ''
            try:
                async with aclosing(
                        with_request_cleanup(generator, [generator], [session],
                                             server_context.session_manager)
                ) as cleanup_generator:
                    async for res in cleanup_generator:
                        if await raw_request.is_disconnected():
                            # Abort the request if the client disconnects.
                            await session.async_abort()
                            return create_error_response(HTTPStatus.BAD_REQUEST,
                                                         'Client disconnected')
                        if counter is not None:
                            counter.update(res.token_ids)
                        final_res = res
                        text += res.response
                        cache_block_ids.append(res.cache_block_ids)
                        remote_token_ids.append(res.token_ids)
                        pd_handoff = res.pd_handoff
                        if res.token_ids:
                            final_token_ids.extend(res.token_ids)
                        if res.logprobs:
                            final_logprobs.extend(res.logprobs)
            except RequestError as e:
                return create_request_error_response(e)

            logprobs = None
            assert final_res is not None
            choice_data = CompletionResponseChoice(
                index=i,
                text=text,
                finish_reason=final_res.finish_reason,
                logprobs=logprobs)
            choices[i] = choice_data

            if with_cache:
                cache_block_ids = cache_block_ids[0]
                remote_token_ids = remote_token_ids[-1][-1:] if remote_token_ids else []

            total_tokens = sum(
                [final_res.input_token_len, final_res.generate_token_len])
            usage.prompt_tokens += final_res.input_token_len
            usage.completion_tokens += final_res.generate_token_len
            usage.total_tokens += total_tokens
            cached_tokens += final_res.cached_tokens

        call_results = await asyncio.gather(*[
            _inner_call(i, generators[i], sessions[i],
                        counters[i] if counters is not None else None)
            for i in range(len(generators))
        ])
        error_response = next(
            (result for result in call_results if result is not None), None)
        if error_response is not None:
            return error_response

        if counters is not None:
            usage.completion_tokens_details = CompletionTokensDetails(
                reasoning_tokens=sum(counter.reasoning_tokens for counter in counters))
        usage.prompt_tokens_details = PromptTokensDetails(cached_tokens=cached_tokens)

        response = CompletionResponse(
            id=request_id,
            created=created_time,
            model=model_name,
            choices=choices,
            usage=usage,
        ).model_dump()

        if with_cache:
            # Cache ownership uses the engine's ID, not the public response ID.
            response['cache_session_id'] = sessions[0].session_id
            response['cache_block_ids'] = cache_block_ids
            response['remote_token_ids'] = remote_token_ids
            response['pd_handoff'] = pd_handoff

        return response
