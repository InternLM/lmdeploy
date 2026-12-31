# Copyright (c) OpenMMLab. All rights reserved.
"""Endpoint for ``POST /v1/messages``."""

from __future__ import annotations

from http import HTTPStatus

import shortuuid
from fastapi import APIRouter, Depends, Request

from lmdeploy.serve.core.chat_runner import ChatRunner, ChatRunnerOptions
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.core.pd import parse_pd_request
from lmdeploy.serve.openai.protocol import ChatCompletionRequest
from lmdeploy.serve.utils.server_utils import validate_json_request
from lmdeploy.serve.utils.streaming_response import ManagedStreamingResponse

from ..adapter import (
    build_message_content_blocks,
    enabled_tools,
    map_finish_reason,
    normalize_tool_choice,
    resolve_thinking,
    to_openai_messages,
    to_openai_tools,
)
from ..errors import create_error_response, create_request_error_response
from ..protocol import MessagesRequest, MessagesResponse, MessageTextBlock, MessageUsage
from ..streaming import stream_messages_response
from .validation import check_request, messages_empty


def register(router: APIRouter, server_context, *, merge_inline_system: bool = False) -> None:
    """Register endpoint onto router."""

    @router.post('/v1/messages', dependencies=[Depends(validate_json_request)])
    async def create_message(request: MessagesRequest, raw_request: Request):
        validation_error = check_request(request, raw_request, server_context)
        if validation_error is not None:
            return validation_error

        try:
            reasoning_effort, template_kwargs = resolve_thinking(request, server_context.async_engine)
        except RequestError as error:
            return create_request_error_response(error)

        # Resolve fallback input when messages is empty.
        parser_messages = None
        resolved_input_ids = None
        if messages_empty(request) and request.input_ids is not None:
            resolved_input_ids = request.input_ids
            if request.image_data is not None:
                image_data = request.image_data
                image_input = []
                if not isinstance(image_data, list):
                    image_data = [image_data]
                for img in image_data:
                    if isinstance(img, str):
                        image_input.append(dict(type='image_url', image_url=dict(url=img)))
                    else:
                        image_input.append(dict(type='image_url', image_url=img))
                text_input = dict(type='text', text=request.input_ids)
                parser_messages = [dict(role='user', content=[text_input] + image_input)]
                resolved_input_ids = None
        else:
            try:
                parser_messages = to_openai_messages(request, merge_inline_system=merge_inline_system)
            except ValueError as err:
                return create_error_response(HTTPStatus.BAD_REQUEST, str(err))

        # Let ChatCompletionRequest choose its tools-dependent default when omitted.
        choice_kwargs = {}
        if request.tool_choice is not None:
            choice_kwargs['tool_choice'] = normalize_tool_choice(request.tool_choice)
        openai_request = ChatCompletionRequest(
            model=request.model,
            messages=parser_messages or [],
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            repetition_penalty=request.repetition_penalty,
            media_io_kwargs=request.media_io_kwargs,
            image_tokens_expanded=request.image_tokens_expanded,
            mm_processor_kwargs=request.mm_processor_kwargs,
            stop=request.stop_sequences,
            tools=to_openai_tools(enabled_tools(request)),
            return_logprob=bool(request.return_logprob),
            return_token_ids=bool(request.return_token_ids),
            return_routed_experts=bool(request.return_routed_experts),
            routed_experts_start_len=request.routed_experts_start_len,
            include_stop_str_in_output=bool(request.include_stop_str_in_output),
            reasoning_effort=reasoning_effort,
            chat_template_kwargs=template_kwargs,
            **choice_kwargs,
        )
        try:
            pd_options = parse_pd_request(
                await raw_request.json(), server_context.async_engine,
                expanded_image_ids=request.input_ids if request.image_tokens_expanded else None)
            chat_runner = await ChatRunner.prepare(
                server_context,
                openai_request,
                ChatRunnerOptions(
                    input_ids=resolved_input_ids,
                    do_preprocess=resolved_input_ids is None,
                    gen_config_kwargs=pd_options,
                ),
            )
            if pd_options['pd_prefill']:
                return await chat_runner.collect_prefill(raw_request)
        except RequestError as error:
            return create_request_error_response(error)

        request_id = f'msg_{shortuuid.random()}'
        chat_request = chat_runner.request

        if request.stream:
            async def stream_generator():
                try:
                    async for event in stream_messages_response(
                            chat_runner.stream(raw_request=raw_request),
                            request_id=request_id,
                            request=chat_request,
                            prompt_token_ids=chat_runner.prompt_token_ids,
                    ):
                        yield event
                finally:
                    await chat_runner.close()

            return ManagedStreamingResponse(
                stream_generator(),
                cleanup_callbacks=[chat_runner.close],
                media_type='text/event-stream',
            )

        try:
            res = await chat_runner.collect(raw_request)
        except RequestError as error:
            return create_request_error_response(error)
        if res.finish_reason == 'abort':
            await chat_runner.discard_routed_experts(res.routed_experts)
            return create_request_error_response(
                RequestError(ErrorCode.REQUEST_CANCELLED, 'Request was aborted before completion.'))

        content_blocks = build_message_content_blocks(
            res.text,
            res.tool_calls,
            res.reasoning_content,
        )
        if not content_blocks:
            content_blocks = [MessageTextBlock(text='')]

        output_token_logprobs = None
        if chat_request.return_logprob and res.logprobs and res.token_ids:
            output_token_logprobs = [
                (tok_logprobs[tok], tok)
                for tok, tok_logprobs in zip(res.token_ids, res.logprobs)
            ]

        response = MessagesResponse(
            id=request_id,
            model=request.model,
            content=content_blocks,
            stop_reason='stop_sequence' if res.stop_sequence is not None else map_finish_reason(res.finish_reason),
            stop_sequence=res.stop_sequence,
            usage=MessageUsage.build(
                input_tokens=res.input_token_len,
                output_tokens=res.generate_token_len,
                cached_tokens=res.cached_tokens,
                thinking_tokens=res.reasoning_tokens,
            ),
            output_ids=res.token_ids if chat_request.return_token_ids else None,
            prompt_token_ids=chat_runner.prompt_token_ids if chat_request.return_token_ids else None,
            output_token_logprobs=output_token_logprobs,
            routed_experts=res.routed_experts if chat_request.return_routed_experts else None,
            weight_version_spans=res.weight_version_spans if chat_request.return_token_ids else None,
        )
        payload = response.model_dump(exclude={'prompt_token_ids'} if not chat_request.return_token_ids else None)
        if payload.get('weight_version_spans') is None:
            payload.pop('weight_version_spans', None)
        return payload
