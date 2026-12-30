# Copyright (c) OpenMMLab. All rights reserved.
"""Protocol models for the OpenAI Responses-compatible endpoint."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypeAlias

import shortuuid
from openai.types.responses import (
    ResponseError,
    ResponseInputItemParam,
    ResponseOutputItem,
    ResponsePrompt,
    ResponseStatus,
    ResponseTextConfig,
    ResponseUsage,
)
from openai.types.responses.response import IncompleteDetails as ResponseIncompleteDetails
from openai.types.responses.response import ToolChoice as ResponseToolChoice
from openai.types.responses.response_create_params import StreamOptions as ResponseStreamOptions
from openai.types.responses.tool import Tool as ResponseTool
from openai.types.shared import Metadata, Reasoning
from pydantic import BaseModel, Field, model_validator

ResponseInputOutputItem: TypeAlias = ResponseInputItemParam | ResponseOutputItem


class ResponsesReasoning(Reasoning):
    """Reasoning options including the Responses ultra effort extension."""

    effort: Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'] | None = None

    @model_validator(mode='before')
    @classmethod
    def accept_sdk_reasoning(cls, value: Any) -> Any:
        if isinstance(value, Reasoning):
            return value.model_dump(exclude_unset=True)
        return value


class ResponsesRequest(BaseModel):
    """Request body for ``POST /v1/responses``.

    Fields are ordered to follow the OpenAI Responses create API reference, with LMDeploy-specific generation knobs kept
    after the official fields.
    Reference: https://developers.openai.com/api/reference/resources/responses/methods/create
    """

    background: bool | None = False
    context_management: list[dict[str, Any]] | None = None
    conversation: str | dict[str, Any] | None = None
    include: (
        list[
            Literal[
                'code_interpreter_call.outputs',
                'computer_call_output.output.image_url',
                'file_search_call.results',
                'message.input_image.image_url',
                'message.output_text.logprobs',
                'reasoning.encrypted_content',
            ],
        ]
        | None
    ) = None
    # Keep raw JSON dictionaries intact: SDK TypedDict validation can discard
    # model-specific image parameters before the adapter sees them. SDK model
    # objects remain supported by the second union branch.
    input: str | list[
        Annotated[dict[str, Any] | ResponseInputOutputItem, Field(union_mode='left_to_right')]
    ] | None = None
    instructions: str | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    max_tool_calls: int | None = None
    metadata: Metadata | None = None
    model: str | None = None
    logit_bias: dict[str, float] | None = None
    parallel_tool_calls: bool | None = True
    previous_response_id: str | None = None
    prompt: ResponsePrompt | None = None
    prompt_cache_key: str | None = None
    prompt_cache_retention: Literal['in-memory', '24h'] | None = None
    reasoning: ResponsesReasoning | None = None
    safety_identifier: str | None = Field(default=None, max_length=64)
    service_tier: Literal['auto', 'default', 'flex', 'scale', 'priority'] | None = 'auto'
    store: bool | None = True
    stream: bool | None = False
    stream_options: ResponseStreamOptions | None = None
    temperature: float | None = None
    text: ResponseTextConfig | dict[str, Any] | None = None
    tool_choice: ResponseToolChoice = 'auto'
    tools: list[ResponseTool | dict[str, Any]] = Field(default_factory=list)
    top_logprobs: int | None = None
    top_p: float | None = None
    truncation: Literal['auto', 'disabled'] | None = 'disabled'
    user: str | None = None

    # LMDeploy-compatible generation extensions.
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    top_k: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    min_p: float | None = None
    ignore_eos: bool | None = False
    skip_special_tokens: bool | None = True
    include_stop_str_in_output: bool | None = False
    request_id: str = Field(default_factory=lambda: f'resp_{shortuuid.random()}')


class ResponsesResponse(BaseModel):
    """Response body for Text V1 ``POST /v1/responses``.

    Fields are ordered to follow the OpenAI Responses return schema.
    Reference: https://developers.openai.com/api/reference/resources/responses/methods/create
    """

    access_programs: dict[str, Any] | None = None
    id: str
    created_at: int
    error: ResponseError | None = None
    incomplete_details: ResponseIncompleteDetails | None = None
    instructions: str | None = None
    metadata: Metadata | None = None
    model: str
    object: Literal['response'] = 'response'
    output: list[ResponseOutputItem] = Field(default_factory=list)
    parallel_tool_calls: bool | None = True
    temperature: float | None = None
    tool_choice: ResponseToolChoice | None = None
    tools: list[ResponseTool | dict[str, Any]] = Field(default_factory=list)
    top_p: float | None = None
    background: bool = False
    completed_at: int | None = None
    conversation: str | dict[str, Any] | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    output_text: str = ''
    previous_response_id: str | None = None
    prompt: ResponsePrompt | None = None
    prompt_cache_key: str | None = None
    prompt_cache_retention: Literal['in-memory', '24h'] | None = None
    reasoning: ResponsesReasoning | None = None
    safety_identifier: str | None = None
    service_tier: Literal['auto', 'default', 'flex', 'scale', 'priority'] | None = 'auto'
    status: ResponseStatus = 'completed'
    text: ResponseTextConfig | dict[str, Any] | None = None
    top_logprobs: int | None = None
    truncation: Literal['auto', 'disabled'] | None = 'disabled'
    usage: ResponseUsage | None = None
    user: str | None = None

    # Existing compatibility echo for clients that expect the request store flag.
    store: bool = False

    def to_api_dict(self) -> dict[str, Any]:
        """Keep required nullable fields while omitting absent optional fields.

        The Responses schema requires these keys even when no value is
        available. A blanket ``exclude_none=True`` drops them from both JSON
        responses and streaming lifecycle events.
        """
        data = self.model_dump(mode='json', exclude_none=True)
        for field in ('access_programs', 'error', 'incomplete_details',
                      'instructions', 'metadata', 'temperature', 'top_p'):
            data.setdefault(field, None)
        for tool in data['tools']:
            if tool.get('type') == 'function':
                # Request fields may be omitted, but the returned FunctionTool
                # requires both keys, with null allowed for unspecified values.
                tool.setdefault('strict', None)
                tool.setdefault('parameters', None)
        return data
