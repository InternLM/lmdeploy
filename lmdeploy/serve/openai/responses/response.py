# Copyright (c) OpenMMLab. All rights reserved.
"""Responses final response construction helpers."""

from __future__ import annotations

import json
from typing import Any, Literal

import shortuuid
from openai.types.responses import (
    ResponseError,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseUsage,
)
from openai.types.responses import (
    ResponseFunctionToolCall as ResponseOutputFunctionCall,
)
from openai.types.responses.response import IncompleteDetails as ResponseIncompleteDetails
from openai.types.responses.response_usage import InputTokensDetails as ResponseInputTokensDetails
from openai.types.responses.response_usage import OutputTokensDetails as ResponseOutputTokensDetails

from lmdeploy.serve.openai.responses.protocol import (
    ResponsesRequest,
    ResponsesResponse,
)
from lmdeploy.serve.openai.utils import filter_parallel_tool_calls


def response_metadata_kwargs(request: ResponsesRequest) -> dict[str, Any]:
    return dict(
        instructions=request.instructions,
        metadata=request.metadata,
        max_output_tokens=request.max_output_tokens,
        max_tool_calls=request.max_tool_calls,
        parallel_tool_calls=request.parallel_tool_calls,
        previous_response_id=request.previous_response_id,
        prompt=request.prompt,
        prompt_cache_key=request.prompt_cache_key,
        prompt_cache_retention=request.prompt_cache_retention,
        reasoning=request.reasoning,
        safety_identifier=request.safety_identifier,
        service_tier=request.service_tier,
        background=bool(request.background),
        conversation=request.conversation,
        store=False,
        temperature=request.temperature,
        text=request.text,
        tool_choice=request.tool_choice,
        tools=request.tools,
        top_logprobs=request.top_logprobs,
        top_p=request.top_p,
        truncation=request.truncation,
        user=request.user,
    )


def _response_status_from_finish_reason(
        finish_reason: str | None) -> Literal['completed', 'incomplete', 'failed', 'cancelled']:
    if finish_reason == 'length':
        return 'incomplete'
    if finish_reason == 'abort':
        return 'cancelled'
    if finish_reason == 'error':
        return 'failed'
    return 'completed'


def _response_error_from_finish_reason(finish_reason: str | None,
                                       error_code: str | None = None,
                                       error_message: str | None = None) -> ResponseError | None:
    if finish_reason == 'error':
        response_code = (
            'invalid_prompt' if error_code in {
                'invalid_request',
                'context_length_exceeded',
                'unsupported_feature',
                'preprocess_failed',
            } else 'server_error')
        return ResponseError(
            code=response_code,
            message=error_message or 'Response generation failed.')
    if finish_reason == 'abort':
        return ResponseError(code='server_error', message='Response generation was cancelled.')
    return None


def function_call_status(arguments: str, finish_reason: str | None) -> Literal['completed', 'incomplete']:
    """A function call cut off before its arguments form valid JSON is incomplete."""
    if finish_reason in ('length', 'error', 'abort'):
        try:
            json.loads(arguments)
        except (ValueError, RecursionError):
            return 'incomplete'
    return 'completed'


def make_reasoning_item(
    text: str,
    *,
    item_id: str | None = None,
    status: Literal['in_progress', 'completed', 'incomplete'] = 'completed',
) -> ResponseReasoningItem:
    return ResponseReasoningItem(
        id=item_id or f'rs_{shortuuid.random()}',
        type='reasoning',
        status=status,
        summary=[],
        content=[{'type': 'reasoning_text', 'text': text}] if text else [],
    )


def make_response(*,
                  request: ResponsesRequest,
                  model_name: str,
                  created_time: int,
                  text: str | None,
                  tool_calls: list[Any] | None = None,
                  reasoning_content: str | None = None,
                  input_tokens: int,
                  output_tokens: int,
                  reasoning_tokens: int,
                  finish_reason: str | None,
                  cached_tokens: int = 0,
                  message_id: str | None = None,
                  error_code: str | None = None,
                  error_message: str | None = None) -> ResponsesResponse:
    text = text or ''
    tool_calls = filter_parallel_tool_calls(tool_calls, request.parallel_tool_calls)
    status = _response_status_from_finish_reason(finish_reason)
    message_status = 'incomplete' if status == 'incomplete' else 'completed'
    incomplete_details = None
    if status == 'incomplete':
        incomplete_details = ResponseIncompleteDetails(reason='max_output_tokens')
    output: list[ResponseOutputItem] = []
    if reasoning_content:
        reasoning_status = 'completed' if status == 'completed' or text or tool_calls else 'incomplete'
        output.append(make_reasoning_item(reasoning_content, status=reasoning_status))
    if text or not (output or tool_calls):
        output.append(
            ResponseOutputMessage(
                id=message_id or f'msg_{shortuuid.random()}',
                type='message',
                role='assistant',
                status=message_status,
                content=[ResponseOutputText(type='output_text', text=text, annotations=[])],
            ))
    if tool_calls:
        for tool_call in tool_calls:
            if isinstance(tool_call, ResponseOutputFunctionCall):
                output.append(tool_call)
                continue
            function = tool_call.function
            call_id = getattr(tool_call, 'id', None) or f'call_{shortuuid.random()}'
            arguments = function.arguments or ''
            output.append(
                ResponseOutputFunctionCall(
                    id=call_id,
                    type='function_call',
                    call_id=call_id,
                    name=function.name,
                    arguments=arguments,
                    status=function_call_status(arguments, finish_reason),
                ))
    return ResponsesResponse(
        id=request.request_id,
        created_at=created_time,
        model=model_name,
        status=status,
        output=output,
        output_text=text,
        usage=ResponseUsage(
            input_tokens=input_tokens,
            input_tokens_details=ResponseInputTokensDetails(
                cached_tokens=cached_tokens,
                cache_write_tokens=0,
                input_tokens_per_turn=[],
                cached_tokens_per_turn=[],
            ),
            output_tokens=output_tokens,
            output_tokens_details=ResponseOutputTokensDetails(
                reasoning_tokens=reasoning_tokens,
                tool_output_tokens=0,
                output_tokens_per_turn=[],
                tool_output_tokens_per_turn=[],
            ),
            total_tokens=input_tokens + output_tokens,
        ),
        error=_response_error_from_finish_reason(
            finish_reason, error_code, error_message),
        incomplete_details=incomplete_details,
        **response_metadata_kwargs(request),
    )
