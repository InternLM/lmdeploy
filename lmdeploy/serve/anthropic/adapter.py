# Copyright (c) OpenMMLab. All rights reserved.
"""Adapters between Anthropic requests and LMDeploy internals."""

from __future__ import annotations

import json
from typing import Any, Literal, TypeVar

import shortuuid

from lmdeploy.serve.core.generation_config import resolve_reasoning_effort_alias, validate_reasoning_effort
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, Tool, ToolChoice, ToolChoiceFuncName
from lmdeploy.serve.parsers.response_parser import _normalize_request_messages
from lmdeploy.serve.parsers.tool_parser.tool_parser import dump_tools

from .protocol import (
    ContentBlockParam,
    CountTokensRequest,
    MessagesRequest,
    MessageTextBlock,
    MessageThinkingBlock,
    MessageToolUseBlock,
    ToolChoiceNoneParam,
    ToolChoiceParam,
    ToolChoiceToolParam,
    ToolParam,
)

_MessageT = TypeVar('_MessageT', bound=dict[str, Any])


def get_model_list(server_context) -> list[str]:
    """Return available model names from the server context."""

    model_names = [server_context.async_engine.model_name]
    cfg = server_context.engine_config
    model_names += getattr(cfg, 'adapters', None) or []
    return model_names


def detect_inline_system_support(chat_template) -> bool:
    """Return whether a chat template renders system messages in-place."""

    if chat_template is None:
        return False

    sentinel = '__lmdeploy_inline_system_sentinel__'
    try:
        prompt = chat_template.messages2prompt([
            dict(role='system', content='system'),
            dict(role='user', content='user'),
            dict(role='system', content=sentinel),
            dict(role='user', content='user'),
        ])
    except Exception:
        return False
    return isinstance(prompt, str) and sentinel in prompt


def enabled_tools(request: MessagesRequest | CountTokensRequest) -> list[ToolParam] | None:
    """Use the same tool definitions for validation, generation and
    counting."""

    if request.tool_choice == 'none' or isinstance(request.tool_choice, ToolChoiceNoneParam):
        return None
    return request.tools


def to_openai_tools(tools: list[ToolParam] | None) -> list[Tool] | None:
    """Convert Anthropic tools into OpenAI protocol tool entries."""

    if not tools:
        return None
    return [
        Tool(
            type='function',
            function=dict(
                name=tool.name,
                description=tool.description,
                parameters=tool.input_schema,
            ),
        ) for tool in tools
    ]


def normalize_tool_choice(tool_choice: ToolChoiceParam) -> ToolChoice | str:
    """Map an explicit Anthropic tool choice to its OpenAI equivalent."""

    if isinstance(tool_choice, ToolChoiceToolParam):
        return ToolChoice(function=ToolChoiceFuncName(name=tool_choice.name))
    choice = tool_choice if isinstance(tool_choice, str) else tool_choice.type
    return 'required' if choice == 'any' else choice


def _safe_parse_tool_input(arguments: str | None) -> dict[str, Any]:
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return dict(raw_arguments=arguments)
    if isinstance(parsed, dict):
        return parsed
    return dict(value=parsed)


def build_message_content_blocks(
    text: str | None,
    tool_calls: list[Any] | None,
    reasoning_content: str | None,
) -> list[MessageTextBlock | MessageThinkingBlock | MessageToolUseBlock]:
    """Build Anthropic message content blocks from parser outputs."""

    blocks: list[MessageTextBlock | MessageThinkingBlock | MessageToolUseBlock] = []
    if reasoning_content:
        blocks.append(MessageThinkingBlock(thinking=reasoning_content))
    if text:
        blocks.append(MessageTextBlock(text=text))
    if tool_calls:
        for tool_call in tool_calls:
            if getattr(tool_call, 'type', None) != 'function' or not getattr(tool_call, 'function', None):
                continue
            blocks.append(
                MessageToolUseBlock(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    input=_safe_parse_tool_input(tool_call.function.arguments),
                ))
    return blocks


def _stringify_block_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if hasattr(value, 'model_dump'):
        value = value.model_dump()
    return json.dumps(value, ensure_ascii=False)


def _text_from_block_content(content: Any, field_name: str) -> str:
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _text_from_blocks(content, field_name=field_name)
    return _stringify_block_value(content)


def _text_from_blocks(blocks: list[ContentBlockParam | dict[str, Any]], field_name: str) -> str:
    out: list[str] = []
    for idx, block in enumerate(blocks):
        if isinstance(block, dict):
            block_type = block.get('type')
            text = block.get('text')
            content = block.get('content')
            tool_use_id = block.get('tool_use_id')
        else:
            block_type = block.type
            text = block.text
            content = block.content
            tool_use_id = block.tool_use_id
        if block_type == 'text':
            if text is None:
                raise ValueError(f'Missing `text` in `{field_name}` content block at index {idx}.')
            out.append(text)
        elif block_type == 'tool_result':
            result_text = _text_from_block_content(content, field_name=f'{field_name}[{idx}].content')
            out.append(f'\n[tool_result id={tool_use_id or ""}]\n{result_text}\n[/tool_result]\n')
        elif block_type == 'tool_use':
            # assistant tool calls ride on ``tool_calls`` (see
            # ``to_lmdeploy_messages``), never flattened into the content
            pass
        elif block_type in ('thinking', 'redacted_thinking'):
            # assistant reasoning rides on ``reasoning_content`` (see
            # ``to_lmdeploy_messages``), never flattened into the content
            pass
        else:
            out.append(f'\n[{block_type}]\n{_stringify_block_value(block)}\n[/{block_type}]\n')
    return ''.join(out)


def text_from_content(content: str | list[ContentBlockParam], field_name: str) -> str:
    """Normalize Anthropic content field to plain text."""

    if isinstance(content, str):
        return content
    return _text_from_blocks(content, field_name=field_name)


def _block_get(block: ContentBlockParam | dict[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _reasoning_from_blocks(blocks: list[ContentBlockParam | dict[str, Any]]) -> str | None:
    """Concatenate ``thinking`` block texts, mirroring the generation path."""

    parts = []
    for block in blocks:
        if _block_get(block, 'type') == 'thinking':
            thinking = _block_get(block, 'thinking')
            if thinking:
                parts.append(thinking)
    return ''.join(parts) or None


def _tool_calls_from_blocks(blocks: list[ContentBlockParam | dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Build OpenAI-style tool calls from ``tool_use`` blocks, mirroring the
    generation path."""

    tool_calls = []
    for block in blocks:
        if _block_get(block, 'type') == 'tool_use':
            tool_calls.append(
                dict(
                    id=_block_get(block, 'id') or f'call_{shortuuid.random()}',
                    type='function',
                    function=dict(
                        name=_block_get(block, 'name') or '',
                        arguments=json.dumps(_block_get(block, 'input') or {}),
                    ),
                ))
    return tool_calls or None


def _convert_image_source_to_url(source: Any) -> str:
    source_type = _block_get(source, 'type')
    if source_type == 'url':
        return _block_get(source, 'url', '')
    if source_type == 'base64':
        media_type = _block_get(source, 'media_type', 'image/jpeg')
        data = _block_get(source, 'data', '')
        if data:
            return f'data:{media_type};base64,{data}'
    return ''


def _convert_system_message(content: str | list[ContentBlockParam]) -> list[dict[str, str]]:
    """Convert Anthropic system content into zero or one chat message.

    Only text blocks are retained when ``content`` is a block list.
    """

    if isinstance(content, str):
        system_text = content
    else:
        system_parts: list[str] = []
        for block in content:
            if _block_get(block, 'type') != 'text':
                continue
            text = _block_get(block, 'text')
            if not text or text.startswith('x-anthropic-billing-header'):
                continue
            system_parts.append(text)
        system_text = ''.join(system_parts)

    if not system_text:
        return []
    return [dict(role='system', content=system_text)]


def _merge_system_messages(messages: list[_MessageT]) -> list[_MessageT]:
    """Move system messages to the front while preserving the message type."""

    system_parts: list[str] = []
    system_message: _MessageT | None = None
    non_system_messages: list[_MessageT] = []
    for message in messages:
        if message['role'] == 'system':
            if system_message is None:
                system_message = message
            system_parts.append(message['content'])
        else:
            non_system_messages.append(message)

    if system_message is None:
        return non_system_messages
    system_message['content'] = ''.join(system_parts)
    return [system_message, *non_system_messages]


def _convert_user_tool_result(block: ContentBlockParam | dict[str, Any]) -> list[dict[str, Any]]:
    content = _block_get(block, 'content')
    tool_content: str | list[dict[str, Any]] = ''
    if isinstance(content, str):
        tool_content = content
    elif isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for item in content:
            if _block_get(item, 'type') == 'text':
                parts.append(dict(type='text', text=_block_get(item, 'text', '')))
            elif _block_get(item, 'type') == 'image':
                url = _convert_image_source_to_url(_block_get(item, 'source', {}))
                if url:
                    parts.append(dict(type='image_url', image_url=dict(url=url)))
        # A separate user image message loses its tool_call_id and interrupts
        # the contiguous tool-result group used by chat templates.
        if any(part['type'] == 'image_url' for part in parts):
            tool_content = parts
        else:
            tool_content = '\n'.join(part['text'] for part in parts)
    return [dict(role='tool',
                 tool_call_id=_block_get(block, 'tool_use_id') or _block_get(block, 'id') or '',
                 content=tool_content)]


def to_openai_messages(
    request: MessagesRequest | CountTokensRequest,
    *,
    merge_inline_system: bool = False,
) -> list[dict[str, Any]]:
    """Convert Anthropic request messages into OpenAI-compatible message
    dicts."""

    openai_messages: list[dict[str, Any]] = []
    if request.system is not None:
        openai_messages.extend(_convert_system_message(request.system))

    for idx, message in enumerate(request.messages):
        if message.role == 'system':
            openai_messages.extend(_convert_system_message(message.content))
            continue

        if isinstance(message.content, str):
            openai_messages.append(dict(role=message.role, content=message.content))
            continue

        openai_message: dict[str, Any] = dict(role=message.role)
        content_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []
        for block_idx, block in enumerate(message.content):
            block_type = _block_get(block, 'type')
            if block_type == 'text':
                text = _block_get(block, 'text')
                if text:
                    content_parts.append(dict(type='text', text=text))
                continue

            if block_type == 'image':
                source = _block_get(block, 'source')
                if source:
                    url = _convert_image_source_to_url(source)
                    if url:
                        content_parts.append(
                            dict(type='image_url', image_url=dict(url=url)))
                continue

            if block_type == 'tool_use':
                tool_calls.append(
                    dict(
                        id=_block_get(block, 'id') or f'call_{shortuuid.random()}',
                        type='function',
                        function=dict(
                            name=_block_get(block, 'name') or '',
                            arguments=json.dumps(_block_get(block, 'input') or {}),
                        ),
                    ))
                continue

            if block_type == 'tool_result':
                if message.role == 'user':
                    # Ordinary user content is a boundary between tool groups.
                    if content_parts:
                        content = (content_parts[0]['text']
                                   if len(content_parts) == 1 and content_parts[0]['type'] == 'text'
                                   else content_parts)
                        openai_messages.append(dict(role='user', content=content))
                        content_parts = []
                    openai_messages.extend(_convert_user_tool_result(block))
                else:
                    result_text = _text_from_block_content(
                        _block_get(block, 'content'),
                        field_name=f'messages[{idx}].content[{block_idx}].content',
                    )
                    content_parts.append(dict(type='text', text=f'Tool result: {result_text}'))
                continue

            if block_type == 'thinking':
                thinking = _block_get(block, 'thinking')
                if thinking is not None:
                    reasoning_parts.append(thinking)
                continue

            if block_type == 'redacted_thinking':
                continue

            content_parts.append(dict(type='text', text=_stringify_block_value(block)))

        if reasoning_parts:
            openai_message['reasoning_content'] = ''.join(reasoning_parts)
        if tool_calls:
            openai_message['tool_calls'] = tool_calls
        if content_parts:
            if len(content_parts) == 1 and content_parts[0]['type'] == 'text':
                openai_message['content'] = content_parts[0]['text']
            else:
                openai_message['content'] = content_parts

        if ('content' in openai_message or 'tool_calls' in openai_message
                or 'reasoning_content' in openai_message):
            openai_messages.append(openai_message)
    if merge_inline_system:
        return _merge_system_messages(openai_messages)
    return openai_messages


def to_lmdeploy_messages(
    request: MessagesRequest | CountTokensRequest,
    *,
    merge_inline_system: bool = False,
) -> list[dict[str, Any]]:
    """Convert Anthropic request messages into LMDeploy chat messages."""

    lm_messages: list[dict[str, Any]] = []
    if request.system is not None:
        lm_messages.extend(_convert_system_message(request.system))
    for idx, message in enumerate(request.messages):
        if message.role == 'system':
            lm_messages.extend(_convert_system_message(message.content))
            continue
        if (message.role == 'user' and isinstance(message.content, list)
                and any(_block_get(block, 'type') == 'tool_result' for block in message.content)):
            user_blocks: list[ContentBlockParam | dict[str, Any]] = []
            for block_idx, block in enumerate(message.content):
                block_type = _block_get(block, 'type')
                if block_type == 'text' and _block_get(block, 'text') is None:
                    raise ValueError(
                        f'Missing `text` in `messages[{idx}].content` content block at index {block_idx}.')
                if block_type == 'tool_result':
                    if user_blocks:
                        user_text = _text_from_blocks(user_blocks, field_name=f'messages[{idx}].content')
                        if user_text:
                            lm_messages.append(dict(role='user', content=user_text))
                        user_blocks = []
                    lm_messages.extend(_convert_user_tool_result(block))
                else:
                    user_blocks.append(block)
            if user_blocks:
                user_text = _text_from_blocks(user_blocks, field_name=f'messages[{idx}].content')
                if user_text:
                    lm_messages.append(dict(role='user', content=user_text))
            continue
        content = text_from_content(message.content, field_name=f'messages[{idx}].content')
        lm_message: dict[str, Any] = dict(role=message.role, content=content)
        if message.role == 'assistant' and isinstance(message.content, list):
            # structured like the generation path; thinking-mode templates
            # (deepseek) require reasoning_content/tool_calls on assistant turns
            reasoning = _reasoning_from_blocks(message.content)
            if reasoning:
                lm_message['reasoning_content'] = reasoning
            tool_calls = _tool_calls_from_blocks(message.content)
            if tool_calls:
                lm_message['tool_calls'] = tool_calls
        lm_messages.append(lm_message)
    if merge_inline_system:
        return _merge_system_messages(lm_messages)
    return lm_messages


_InternalReasoningEffort = Literal['low', 'medium', 'high', 'max']
_INTERNAL_REASONING_EFFORTS: frozenset[str] = frozenset({'low', 'medium', 'high', 'max'})
_ANTHROPIC_REASONING_EFFORTS_BY_ARCH: dict[str, tuple[str, ...]] = {
    'Glm5NextForConditionalGeneration': ('low', 'high', 'max'),
    'GptOssForCausalLM': ('low', 'medium', 'high'),
}


def resolve_thinking(
    request: MessagesRequest | CountTokensRequest,
    async_engine,
) -> tuple[_InternalReasoningEffort | None, dict[str, bool] | None]:
    """Use the same thinking settings for generation and token counting."""
    effort = request.output_config.effort if request.output_config is not None else None
    effort = resolve_reasoning_effort_alias(async_engine, effort)
    validate_reasoning_effort(async_engine, effort, supported_by_arch=_ANTHROPIC_REASONING_EFFORTS_BY_ARCH)
    resolved_effort: _InternalReasoningEffort | None = (
        effort if effort in _INTERNAL_REASONING_EFFORTS else None
    )
    if request.thinking is None:
        return resolved_effort, None
    if request.thinking.type == 'disabled':
        return None, {'enable_thinking': False}
    return resolved_effort, {'enable_thinking': True}


def render_count_tools(
    response_parser_cls,
    tools: list[Tool] | None,
    tool_choice: ToolChoiceParam | None = None,
) -> list[dict] | None:
    """Render tools the way this model's generation path renders them.

    Templates disagree on the shape they expect: most read the dumped
    function schema, GPT-OSS reads the full `type`/`function` wrapper. The
    parser class owns that choice for generation, so counting asks it too
    instead of guessing.
    """

    if not tools:
        return None
    choice_kwargs = {}
    if tool_choice is not None:
        normalized_choice = normalize_tool_choice(tool_choice)
        if normalized_choice == 'none':
            return None
        choice_kwargs['tool_choice'] = normalized_choice
    request = ChatCompletionRequest(model='', messages=[], tools=tools, **choice_kwargs)
    # no parser configured, or a lightweight stub injected by a test
    render = getattr(response_parser_cls, 'render_tools', None)
    if render is None:
        return dump_tools(request).tools
    return render(request)


def count_input_tokens(async_engine,
                       messages: list[dict[str, str]],
                       tools: list[dict] | None = None,
                       chat_template_kwargs: dict | None = None) -> int:
    """Approximate Anthropic token counting using LMDeploy
    tokenizer/template."""

    # Tool schemas are rendered into the prompt by the chat template, so a
    # count that leaves them out is not the count the same request produces.
    # `tools` arrives in the model-specific shape `render_count_tools` builds.
    normalized = _normalize_request_messages(messages)
    if normalized is not None:
        messages = normalized
    prompt = async_engine.chat_template.messages2prompt(messages,
                                                        tools=tools,
                                                        **(chat_template_kwargs or {}))
    token_ids = async_engine.tokenizer.encode(prompt, add_bos=True)
    return len(token_ids)


def map_finish_reason(reason: str | None) -> str:
    """Map LMDeploy/OpenAI-like finish reason to Anthropic stop reason."""

    mapping = {
        'stop': 'end_turn',
        'length': 'max_tokens',
        'tool_calls': 'tool_use',
        'parse_error': 'parse_error',
        'abort': 'stop_sequence',
        'error': 'stop_sequence',
    }
    return mapping.get(reason, 'end_turn')
