# Copyright (c) OpenMMLab. All rights reserved.
"""Protocol-neutral runner for chat-like serving endpoints."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from lmdeploy.messages import GenerationConfig
from lmdeploy.serve.core.generation_config import build_generation_config
from lmdeploy.serve.openai.protocol import AllowedToolChoice, ChatCompletionRequest, DeltaMessage, ToolChoice
from lmdeploy.serve.parsers.response_parser import is_mandatory_tool_choice
from lmdeploy.serve.parsers.tool_parser.tool_parser import ToolParser
from lmdeploy.serve.utils.request_cleanup import cleanup_result_generators
from lmdeploy.utils import get_logger

from .content_stop import ChatContentStop
from .exceptions import ErrorCode, RequestError
from .pd import prefill_response

logger = get_logger('lmdeploy')


@dataclass
class ChatRunnerOptions:
    """Endpoint-specific runtime knobs for the shared chat runner."""

    input_ids: list[int] | None = None
    do_preprocess: bool = True
    adapter_name: str | None = None
    gen_config_kwargs: dict[str, Any] = field(default_factory=dict)
    preprocess_kwargs: dict[str, Any] = field(default_factory=dict)
    match_glm_content_stop: bool = False


@dataclass
class ChatStreamChunk:
    """One parsed protocol-neutral delta from a chat generation stream."""

    delta_message: DeltaMessage
    tool_emitted: bool
    finish_reason: str | None
    token_ids: list[int]
    logprobs: list[dict[int, float]] | None
    input_token_len: int
    generate_token_len: int
    cached_tokens: int
    routed_experts: Any = None
    cache_block_ids: list[int] | None = None
    pd_handoff: dict | None = None
    reasoning_tokens: int | None = None
    is_last_delta: bool = True
    stop_sequence: str | None = None
    weight_version_spans: list[list[int]] | None = None


@dataclass
class ChatResult:
    """Complete parsed result from a chat generation request."""

    text: str | None
    tool_calls: list[Any] | None
    reasoning_content: str | None
    finish_reason: str | None
    input_token_len: int
    generate_token_len: int
    cached_tokens: int
    token_ids: list[int]
    logprobs: list[dict[int, float]]
    routed_experts: Any = None
    cache_block_ids: list[Any] = field(default_factory=list)
    remote_token_ids: list[Any] = field(default_factory=list)
    pd_handoff: dict | None = None
    reasoning_tokens: int | None = None
    stop_sequence: str | None = None
    weight_version_spans: list[list[int]] | None = None


@dataclass
class ChatRunner:
    """Prepared shared chat generation run."""

    request: ChatCompletionRequest
    response_parser: Any
    gen_config: GenerationConfig
    session: Any
    result_generator: Any
    session_manager: Any
    engine: Any = None
    prompt_text: str | None = None
    prompt_token_ids: list[int] | None = None
    content_stop: ChatContentStop | None = None
    trace: Any = None
    _closed: bool = False

    @classmethod
    async def prepare(
        cls,
        server_context,
        request: ChatCompletionRequest,
        options: ChatRunnerOptions | None = None,
    ) -> ChatRunner:
        """Prepare a chat-like request for streaming or non-streaming
        consumption."""
        options = options or ChatRunnerOptions()
        parser_cls = server_context.response_parser_cls

        try:
            if isinstance(request.tool_choice, ToolChoice):
                name = request.tool_choice.function.name
                matches = sum(tool.function.name == name for tool in request.tools or [])
                if matches != 1:
                    raise ValueError(f'Named tool_choice {name!r} must match exactly one declared tool.')
            if ((request.tool_choice == 'required'
                 or (isinstance(request.tool_choice, AllowedToolChoice)
                     and request.tool_choice.allowed_tools.mode == 'required'))
                    and not parser_cls.supports_required_tool_choice):
                raise ValueError(
                    f'Response parser {parser_cls.__name__!r} does not support `tool_choice="required"`.')
            response_parser = parser_cls(request)
            parsed_request = response_parser.request
        except ValueError as err:
            raise RequestError(ErrorCode.INVALID_REQUEST, str(err)) from err

        gen_config = _build_runner_generation_config(
            parsed_request,
            server_context,
            options.gen_config_kwargs,
        )
        content_stop = None
        # Recipe supports the same parsed-content stops on all chat-like endpoints.
        match_content = options.match_glm_content_stop or getattr(response_parser, 'match_content_stop', False)
        if (match_content and gen_config.stop_words and not gen_config.ignore_eos
                and getattr(response_parser, 'supports_glm_content_stop', False)):
            engine_words = []
            multi_token_words = []
            tokenizer = server_context.async_engine.tokenizer
            for word in gen_config.stop_words:
                # indexes_containing_token() skips words that encode to more than one ID.
                if word and len(tokenizer.encode(word, add_bos=False)) > 1:
                    multi_token_words.append(word)
                else:
                    engine_words.append(word)
            if multi_token_words:
                gen_config.stop_words = engine_words or None
                content_stop = ChatContentStop(multi_token_words, gen_config.include_stop_str_in_output,
                                               response_parser.preview_stop_text,
                                               getattr(response_parser, 'resolve_content_separator', None))
        adapter_name = options.adapter_name
        if adapter_name is None and parsed_request.model != server_context.async_engine.model_name:
            adapter_name = parsed_request.model

        migration = gen_config.migration_request
        input_ids = options.input_ids
        if migration is not None and migration.handoff is not None and migration.prompt_token_ids is not None:
            input_ids = migration.prompt_token_ids
            # The IDs now belong to the input, not the copied generation config.
            migration.prompt_token_ids = None
        engine_messages = None if input_ids is not None else parsed_request.messages
        do_preprocess = options.do_preprocess and input_ids is None
        if migration is not None and migration.handoff is not None and migration.handoff.multimodal_spans:
            engine_messages = parsed_request.messages
            do_preprocess = True
        session = server_context.create_session(parsed_request.session_id)
        try:
            preprocessed = await server_context.async_engine.preprocess(
                engine_messages,
                session,
                gen_config=gen_config,
                tools=parsed_request.tools,
                reasoning_effort=parsed_request.reasoning_effort,
                do_preprocess=do_preprocess,
                adapter_name=adapter_name,
                trace_model=parsed_request.model,
                chat_template_kwargs=_chat_template_kwargs_from_request(parsed_request),
                input_ids=input_ids,
                media_io_kwargs=parsed_request.media_io_kwargs,
                image_tokens_expanded=parsed_request.image_tokens_expanded,
                mm_processor_kwargs=parsed_request.mm_processor_kwargs,
                **options.preprocess_kwargs,
            )
            if getattr(response_parser, 'requires_output_chunks', False):
                response_parser.bind_generation_config(preprocessed.gen_config)
            if content_stop is not None:
                gen_config = preprocessed.gen_config
                # PyTorch disables an unsatisfiable minimum after resolving max_new_tokens.
                # Use that same threshold for text stops without changing the engine's config.
                if (gen_config.min_new_tokens and gen_config.min_new_tokens > gen_config.max_new_tokens
                        and server_context.async_engine.backend == 'pytorch'):
                    gen_config = replace(gen_config, min_new_tokens=0)
            prompt_token_ids = (list(preprocessed.inputs['input_ids'])
                                if parsed_request.return_token_ids or gen_config.pd_prefill else None)
            generate_kwargs = {'content_stop': content_stop} if content_stop is not None else {}
            result_generator = server_context.async_engine.generate(
                preprocessed, stream_response=True, **generate_kwargs)
        except BaseException:
            # This runner owns the newly created API session even if engine
            # preprocessing fails before it takes ownership (e.g. grammar
            # compilation). Also release it on cancellation during preparation.
            server_context.session_manager.remove(session)
            raise
        return cls(
            request=parsed_request,
            response_parser=response_parser,
            gen_config=gen_config,
            session=session,
            result_generator=result_generator,
            session_manager=server_context.session_manager,
            engine=server_context.async_engine,
            content_stop=content_stop,
            prompt_text=preprocessed.inputs.get('prompt') if parsed_request.return_prompt_text else None,
            prompt_token_ids=prompt_token_ids,
            trace=getattr(preprocessed, 'trace', None),
        )

    async def close(self, *, record_reasoning: bool = True) -> None:
        """Close the engine generator and remove the API session."""
        if self._closed:
            return
        self._closed = True
        if record_reasoning and self.trace is not None:
            self.trace.record_reasoning(self.response_parser)
        cleanup_task = asyncio.create_task(
            cleanup_result_generators(
                [self.result_generator],
                [self.session],
                self.session_manager,
            ),
            name='chat_runner_cleanup',
        )
        await asyncio.shield(cleanup_task)

    @contextmanager
    def _bind_disconnect(self, raw_request):
        """Bind the client-disconnect probe for suspend waits when present."""
        probe = getattr(raw_request, 'is_disconnected', None) if raw_request is not None else None
        if probe is None:
            yield
            return
        previous = getattr(self.session, '_is_disconnected', None)
        self.session._is_disconnected = probe
        try:
            yield
        finally:
            self.session._is_disconnected = previous

    async def discard_routed_experts(self, raw_routes: Any) -> None:
        keys = _routed_expert_keys(raw_routes)
        if not keys or self.engine is None:
            return
        try:
            await asyncio.shield(self.engine.discard_routed_experts_keys(keys))
        except BaseException:
            logger.exception('[chat_runner] failed to discard routed-expert keys')

    _discard_routed_experts = discard_routed_experts

    async def stream(self, *, collect_token_metadata: bool = False,
                     raw_request=None) -> AsyncGenerator[ChatStreamChunk, None]:
        """Yield parser-normalized streaming chunks and clean up the
        session."""
        streaming_tools = False
        tracked_calls: dict[int, str | None] | None = {} if self._tracks_tool_calls() else None
        return_token_metadata = bool(
            collect_token_metadata
            or self.request.return_token_ids
            or self.request.logprobs
            or self.request.return_logprob
        )
        try:
            with self._bind_disconnect(raw_request):
                async for res in self.result_generator:
                    delta_text = res.response or ''
                    delta_token_ids = res.token_ids if res.token_ids is not None else []
                    try:
                        parser_kwargs = {}
                        if getattr(self.response_parser, 'requires_output_chunks', False):
                            parser_kwargs['engine_final'] = res.finish_reason is not None
                            # Older output-chunk parsers accept only the two final flags.
                            if getattr(self.response_parser, 'requires_finish_reason', False):
                                parser_kwargs['finish_reason'] = res.finish_reason
                        stream_deltas = self.response_parser.stream_chunk(
                            delta_text,
                            delta_token_ids,
                            final=res.finish_reason is not None,
                            **parser_kwargs,
                        )
                        if self.content_stop is not None:
                            if res.finish_reason == 'stop' and delta_token_ids:
                                # The engine included its terminal ID. Preserve that stop and flush any pending prefix.
                                stream_deltas = self.content_stop.filter_deltas([], final=True) + stream_deltas
                            else:
                                stream_deltas = self.content_stop.filter_deltas(
                                    stream_deltas, final=res.finish_reason is not None,
                                    can_stop=res.generate_token_len > (self.gen_config.min_new_tokens or 0))
                        if not stream_deltas:
                            # With no visible parser output, emit only when this
                            # engine result still carries transport-level data.
                            has_token_metadata = return_token_metadata and bool(delta_token_ids)
                            if (
                                res.finish_reason is None
                                and not has_token_metadata
                                and res.cache_block_ids is None
                            ):
                                continue
                            stream_deltas = [(DeltaMessage(role='assistant', content=''), False)]

                    except Exception as err:
                        await self.discard_routed_experts(getattr(res, 'routed_experts', None))
                        raise RequestError(ErrorCode.INVALID_REQUEST, f'Failed to parse output: {err}') from err

                    for delta_index, (delta_message, tool_emitted) in enumerate(stream_deltas):
                        if tool_emitted:
                            streaming_tools = True

                        is_last_delta = delta_index == len(stream_deltas) - 1
                        stop_sequence = getattr(res, 'stop_sequence', None)
                        finish_reason = res.finish_reason if is_last_delta else None
                        if (finish_reason in ('length', 'stop') and self.content_stop is not None
                                and self.content_stop.matched):
                            finish_reason, stop_sequence = 'stop', self.content_stop.matched
                        if tracked_calls is not None:
                            try:
                                if delta_message.tool_calls:
                                    for call in delta_message.tool_calls:
                                        name = call.function.name if call.function is not None else None
                                        if name:
                                            tracked_calls[call.index] = name
                                        else:
                                            tracked_calls.setdefault(call.index, None)
                                        self._validate_emitted_tool_calls(list(tracked_calls.values()))
                                if (self._requires_tool_call() and finish_reason in ('stop', 'tool_calls')
                                        and stop_sequence is None):
                                    self._validate_tool_output([name or '' for name in tracked_calls.values()])
                            except BaseException:
                                await self.discard_routed_experts(getattr(res, 'routed_experts', None))
                                raise
                        if (
                                self.request.tool_choice != 'none'
                                and self.response_parser.tool_parser is not None
                                and finish_reason == 'stop'
                                and stop_sequence is None
                                and streaming_tools):
                            finish_reason = 'tool_calls'

                        yield ChatStreamChunk(
                            delta_message=delta_message,
                            tool_emitted=tool_emitted,
                            finish_reason=finish_reason,
                            token_ids=delta_token_ids if is_last_delta else [],
                            logprobs=res.logprobs if is_last_delta else None,
                            input_token_len=res.input_token_len,
                            generate_token_len=res.generate_token_len,
                            cached_tokens=res.cached_tokens,
                            routed_experts=res.routed_experts if finish_reason is not None else None,
                            cache_block_ids=res.cache_block_ids,
                            pd_handoff=res.pd_handoff,
                            reasoning_tokens=self.response_parser.reasoning_tokens,
                            is_last_delta=is_last_delta,
                            stop_sequence=stop_sequence if is_last_delta else None,
                            weight_version_spans=(
                                getattr(res, 'weight_version_spans', None)
                                if is_last_delta and finish_reason is not None else None),
                        )
        except Exception:
            # Closing an unfinished engine stream after a parser or validation
            # failure must not look like a client disconnect.
            if hasattr(self.session, 'output_error'):
                self.session.output_error = True
            raise
        finally:
            await self.close()

    async def collect_prefill(self, raw_request):
        """Drain the prefill phase; only Decode parses the complete answer."""
        handoff = None
        try:
            async for result in self.result_generator:
                if await raw_request.is_disconnected():
                    await self.session.async_abort()
                    raise RequestError(ErrorCode.REQUEST_CANCELLED, 'Client disconnected')
                if result.pd_handoff is not None:
                    handoff = result.pd_handoff
        finally:
            await self.close(record_reasoning=False)
        return prefill_response(handoff, self.prompt_token_ids, self.prompt_text)

    async def _collect_content_stream(self, raw_request) -> ChatResult:
        """Collect the same parsed deltas on which a streaming request would
        stop."""
        content = []
        reasoning = []
        tools = []
        token_ids = []
        logprobs = []
        cache_blocks = []
        remote_ids = []
        last = None
        stream = self.stream(collect_token_metadata=True, raw_request=raw_request)
        try:
            async for chunk in stream:
                if raw_request is not None and await raw_request.is_disconnected():
                    await self.session.async_abort()
                    raise RequestError(ErrorCode.INVALID_REQUEST, 'Client disconnected')
                last = chunk
                message = chunk.delta_message
                if message.content:
                    content.append(message.content)
                if message.reasoning_content:
                    reasoning.append(message.reasoning_content)
                if message.tool_calls:
                    tools.extend(message.tool_calls)
                if chunk.is_last_delta:
                    token_ids.extend(chunk.token_ids)
                    logprobs.extend(chunk.logprobs or [])
                    cache_blocks.append(chunk.cache_block_ids)
                    remote_ids.append(chunk.token_ids)
            if last is None:
                raise RequestError(ErrorCode.INTERNAL_ERROR, 'No generation output from engine.')
            return ChatResult(
                text=''.join(content) or None,
                tool_calls=ToolParser.build_tool_calls(tools) or None,
                reasoning_content=''.join(reasoning) or None,
                finish_reason=last.finish_reason,
                input_token_len=last.input_token_len,
                generate_token_len=last.generate_token_len,
                cached_tokens=last.cached_tokens,
                token_ids=token_ids,
                logprobs=logprobs,
                routed_experts=last.routed_experts,
                cache_block_ids=cache_blocks,
                remote_token_ids=remote_ids,
                pd_handoff=last.pd_handoff,
                reasoning_tokens=last.reasoning_tokens,
                stop_sequence=last.stop_sequence,
                weight_version_spans=last.weight_version_spans,
            )
        except BaseException:
            await self._discard_routed_experts(getattr(last, 'routed_experts', None))
            raise
        finally:
            await stream.aclose()

    async def collect(self, raw_request=None) -> ChatResult:
        """Collect, parse, and clean up a non-streaming generation."""
        if self.content_stop is not None:
            return await self._collect_content_stream(raw_request)
        final_res = None
        text = ''
        final_token_ids: list[int] = []
        final_logprobs: list[dict[int, float]] = []
        cache_block_ids: list[Any] = []
        remote_token_ids: list[Any] = []
        output_chunks: list[tuple[str, list[int], bool]] | None = (
            [] if getattr(self.response_parser, 'requires_output_chunks', False) else None)
        completed = False
        try:
            with self._bind_disconnect(raw_request):
                async for res in self.result_generator:
                    if raw_request is not None and await raw_request.is_disconnected():
                        await self.session.async_abort()
                        raise RequestError(ErrorCode.INVALID_REQUEST, 'Client disconnected')
                    final_res = res
                    text += res.response or ''
                    if output_chunks is not None:
                        # Keep even empty-text batches: their IDs may complete a
                        # UTF-8 character in the following native decode result.
                        output_chunks.append((res.response or '', res.token_ids or [], res.finish_reason is not None))
                    if res.token_ids:
                        final_token_ids.extend(res.token_ids)
                    if res.logprobs:
                        final_logprobs.extend(res.logprobs)
                    cache_block_ids.append(res.cache_block_ids)
                    remote_token_ids.append(res.token_ids)
                completed = final_res is not None
        finally:
            try:
                await self.close(record_reasoning=not completed)
            except BaseException:
                await self._discard_routed_experts(getattr(final_res, 'routed_experts', None))
                raise

        if final_res is None:
            raise RequestError(ErrorCode.INTERNAL_ERROR, 'No generation output from engine.')

        try:
            try:
                parser_kwargs = {}
                if output_chunks is not None:
                    parser_kwargs['output_chunks'] = output_chunks
                    if getattr(self.response_parser, 'requires_finish_reason', False):
                        parser_kwargs['finish_reason'] = final_res.finish_reason
                text, tool_calls, reasoning_content = self.response_parser.parse_complete(
                    text, final_token_ids, **parser_kwargs)
                if (isinstance(tool_calls, list) and len(tool_calls) and final_res.finish_reason == 'stop'
                        and getattr(final_res, 'stop_sequence', None) is None):
                    final_res.finish_reason = 'tool_calls'
            except Exception as err:
                raise RequestError(ErrorCode.INVALID_REQUEST, f'Failed to parse output: {err}') from err

            if self._tracks_tool_calls():
                names = [call['function']['name'] if isinstance(call, dict) else call.function.name
                         for call in tool_calls or []]
                if names:
                    self._validate_emitted_tool_calls(names)
                if (self._requires_tool_call() and final_res.finish_reason in ('stop', 'tool_calls')
                        and getattr(final_res, 'stop_sequence', None) is None):
                    self._validate_tool_output(names)
        except BaseException:
            await self.discard_routed_experts(getattr(final_res, 'routed_experts', None))
            raise
        finally:
            if self.trace is not None:
                self.trace.record_reasoning(self.response_parser)

        return ChatResult(
            text=text,
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
            finish_reason=final_res.finish_reason,
            input_token_len=final_res.input_token_len,
            generate_token_len=final_res.generate_token_len,
            cached_tokens=final_res.cached_tokens,
            token_ids=final_token_ids,
            logprobs=final_logprobs,
            routed_experts=final_res.routed_experts,
            cache_block_ids=cache_block_ids,
            remote_token_ids=remote_token_ids,
            pd_handoff=final_res.pd_handoff,
            reasoning_tokens=self.response_parser.reasoning_tokens,
            stop_sequence=getattr(final_res, 'stop_sequence', None),
            weight_version_spans=getattr(final_res, 'weight_version_spans', None),
        )

    def _requires_tool_call(self) -> bool:
        return is_mandatory_tool_choice(self.request.tool_choice)

    def _tracks_tool_calls(self) -> bool:
        return self._requires_tool_call() or isinstance(self.request.tool_choice, AllowedToolChoice)

    def _validate_emitted_tool_calls(self, names: list[str | None]) -> None:
        """Validate emitted tool call names and cardinality immediately,
        regardless of how generation terminates."""
        choice = self.request.tool_choice
        if isinstance(choice, ToolChoice):
            expected = choice.function.name
            if len(names) > 1 or any(name is not None and name != expected for name in names):
                raise RequestError(ErrorCode.INTERNAL_ERROR,
                                   f'Generated output did not contain exactly one call to the named tool {expected!r}.')
        elif isinstance(choice, AllowedToolChoice):
            allowed = {
                t['function']['name']
                for t in choice.allowed_tools.tools
                if isinstance(t, dict) and isinstance(t.get('function'), dict) and 'name' in t['function']
            }
            if any(name is not None and name not in allowed for name in names):
                raise RequestError(ErrorCode.INTERNAL_ERROR, 'Generated output contained a disallowed tool call.')

    def _validate_tool_output(self, names: list[str]) -> None:
        """Validate mandatory calls on normal completion, before reporting
        success."""
        self._validate_emitted_tool_calls(names)
        choice = self.request.tool_choice
        if isinstance(choice, ToolChoice):
            name = choice.function.name
            if names != [name]:
                raise RequestError(ErrorCode.INTERNAL_ERROR,
                                   f'Generated output did not contain exactly one call to the named tool {name!r}.')
        elif self._requires_tool_call() and (not names or not all(names)):
            raise RequestError(ErrorCode.INTERNAL_ERROR, 'Generated output did not contain a required tool call.')


def _routed_expert_keys(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list | tuple) and value and all(isinstance(key, str) for key in value):
        return list(value)
    return []


def _build_runner_generation_config(
    request: ChatCompletionRequest,
    server_context,
    gen_config_kwargs: dict[str, Any],
) -> GenerationConfig:
    gen_config_kwargs = _normalize_runner_gen_config_kwargs(request, gen_config_kwargs)
    max_new_tokens = request.max_completion_tokens
    if max_new_tokens is None:
        max_new_tokens = request.max_tokens
    response_format = request.response_format
    if isinstance(response_format, dict):
        request = request.model_copy(update={'response_format': None})
        gen_config_kwargs['response_format'] = response_format
    stop_words = request.stop
    if isinstance(stop_words, str):
        stop_words = [stop_words]
    return build_generation_config(
        request,
        server_context.default_gen_config,
        max_new_tokens=max_new_tokens,
        stop_words=stop_words,
        **gen_config_kwargs,
    )


def _normalize_runner_gen_config_kwargs(
    request: ChatCompletionRequest,
    gen_config_kwargs: dict[str, Any],
) -> dict[str, Any]:
    gen_config_kwargs = dict(gen_config_kwargs)
    if 'logprobs' in gen_config_kwargs:
        return gen_config_kwargs
    if request.logprobs:
        gen_config_kwargs['logprobs'] = request.top_logprobs or 1
    elif request.return_logprob:
        gen_config_kwargs['logprobs'] = 1
    elif {'logprobs', 'top_logprobs', 'return_logprob'} & request.model_fields_set:
        gen_config_kwargs['logprobs'] = None
    return gen_config_kwargs


def _chat_template_kwargs_from_request(request: ChatCompletionRequest) -> dict | None:
    chat_template_kwargs = dict(request.chat_template_kwargs or {})
    if request.enable_thinking is not None and chat_template_kwargs.get('enable_thinking') is None:
        chat_template_kwargs['enable_thinking'] = request.enable_thinking
    return chat_template_kwargs or None
