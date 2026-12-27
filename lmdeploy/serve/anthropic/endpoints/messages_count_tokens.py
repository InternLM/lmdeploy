# Copyright (c) OpenMMLab. All rights reserved.
"""Endpoint for ``POST /v1/messages/count_tokens``."""

from __future__ import annotations

from http import HTTPStatus

from fastapi import APIRouter, Depends, Request

from lmdeploy.serve.core.exceptions import RequestError
from lmdeploy.serve.utils.server_utils import validate_json_request

from ..adapter import (
    count_input_tokens,
    enabled_tools,
    get_model_list,
    render_count_tools,
    resolve_thinking,
    to_lmdeploy_messages,
    to_openai_tools,
)
from ..errors import create_error_response, create_request_error_response
from ..protocol import CountTokensRequest, CountTokensResponse
from .validation import validate_tool_choice_tools


def _validate_headers(raw_request: Request):
    anthropic_version = raw_request.headers.get('anthropic-version')
    if not anthropic_version:
        return create_error_response(HTTPStatus.BAD_REQUEST, 'Missing required header: anthropic-version')
    return None


def register(router: APIRouter, server_context, *, merge_inline_system: bool = False) -> None:
    """Register endpoint onto router."""

    @router.post('/v1/messages/count_tokens', dependencies=[Depends(validate_json_request)])
    async def count_tokens(request: CountTokensRequest, raw_request: Request):
        header_error = _validate_headers(raw_request)
        if header_error is not None:
            return header_error

        if request.model not in get_model_list(server_context):
            return create_error_response(
                HTTPStatus.NOT_FOUND,
                f'The model {request.model!r} does not exist.',
                error_type='not_found_error',
            )

        tool_choice_error = validate_tool_choice_tools(request)
        if tool_choice_error is not None:
            return tool_choice_error

        try:
            reasoning_effort, template_kwargs = resolve_thinking(request, server_context.async_engine)
            if reasoning_effort is not None:
                template_kwargs = dict(template_kwargs or {}, reasoning_effort=reasoning_effort)
            messages = to_lmdeploy_messages(request, merge_inline_system=merge_inline_system)
            tools = render_count_tools(getattr(server_context, 'response_parser_cls', None),
                                       to_openai_tools(enabled_tools(request)),
                                       request.tool_choice)
            input_tokens = count_input_tokens(
                server_context.async_engine,
                messages,
                tools=tools,
                chat_template_kwargs=template_kwargs)
        except RequestError as error:
            return create_request_error_response(error)
        except (ValueError, AssertionError) as err:
            # chat templates validate message shapes with assert; e.g. deepseek
            # rejects a thinking-mode assistant turn without reasoning_content
            return create_error_response(HTTPStatus.BAD_REQUEST, str(err))

        return CountTokensResponse(input_tokens=input_tokens).model_dump()
