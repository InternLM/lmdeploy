# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from deepseek-ai/DeepSeek-V4.1 encoding/encoding.py.
"""DeepSeek-V4.1 Text and Vision Encoding.

A self-contained implementation for encoding/decoding DeepSeek-V4.1 chat messages with tool calling, thinking mode,
quick instruction tasks, and image content blocks.

V4.1 changes relative to V4:

1. DSML tag names: tool calls are wrapped in ``<｜DSML｜ calls>`` blocks with ``<｜DSML｜ invoke>`` /
   ``<｜DSML｜ parameter>`` tags (leading-space tag names).
2. Numeric reasoning effort: ``Reasoning Effort: {budget} (range 1-100, ...)``. Accepts an ``int`` in ``[1, 100]`` or
   one of ``"low"``/``"high"``/``"max"`` (mapped to 50/75/100). Defaults to ``"high"``. Only rendered in thinking mode
   at message index 0.
3. Mid-conversation system messages are supported via the ``<｜System｜>`` token. A mid-conversation system message
   behaves like a user message for the purpose of appending the assistant generation header.
4. Control-token boundary tracking: encoded prompts are ``str`` subclasses recording exact template control-token spans
   so :func:`tokenize_prompt` encodes literal special-token spellings in user/tool text as ordinary text while
   preserving only the 8 grounding markers inside assistant content, reasoning, and tool arguments.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable
from functools import lru_cache
from string import Formatter
from threading import Lock
from typing import Any

# ============================================================
# Special Tokens
# ============================================================

bos_token: str = '<｜begin▁of▁sentence｜>'
eos_token: str = '<｜end▁of▁sentence｜>'
thinking_start_token: str = '<think>'
thinking_end_token: str = '</think>'
dsml_token: str = '｜DSML｜'

USER_SP_TOKEN = '<｜User｜>'
ASSISTANT_SP_TOKEN = '<｜Assistant｜>'
SYSTEM_SP_TOKEN = '<｜System｜>'
LATEST_REMINDER_SP_TOKEN = '<｜latest_reminder｜>'

IMAGE_PLACEHOLDER = '<｜deepseek_image｜>'
IMAGE_TAG_PATTERN = re.compile(r'<image>(.*?)</image>', re.DOTALL)

# Task special tokens for internal classification tasks
DS_TASK_SP_TOKENS = {
    'action': '<｜action｜>',
    'query': '<｜query｜>',
    'authority': '<｜authority｜>',
    'domain': '<｜domain｜>',
    'title': '<｜title｜>',
    'read_url': '<｜read_url｜>',
}
VALID_TASKS = set(DS_TASK_SP_TOKENS.keys())


class _Prompt(str):
    """Keep template control-token boundaries without changing the prompt
    text."""

    special_spans: tuple[tuple[int, int], ...]
    recipe = False

    def __new__(
        cls,
        text: str,
        special_spans: tuple[tuple[int, int], ...] = (),
    ) -> _Prompt:
        result = super().__new__(cls, text)
        result.special_spans = special_spans
        return result

    def __add__(self, other: str) -> _Prompt:
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([self, other])

    def __radd__(self, other: str) -> _Prompt:
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([other, self])


def _join_prompts(parts: Iterable[str], separator: str = '') -> _Prompt:
    """Join prompt fragments with a separator while preserving special-token
    spans."""
    texts: list[str] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for part in parts:
        if texts:
            offset += len(separator)
        if isinstance(part, _Prompt):
            spans.extend((start + offset, end + offset) for start, end in part.special_spans)
        texts.append(part)
        offset += len(part)
    return _Prompt(separator.join(texts), tuple(spans))


def _special(text: str) -> _Prompt:
    """Wrap a control token string as a prompt marked entirely as a special
    span."""
    return _Prompt(text, ((0, len(text)), ) if text else ())


def _format_prompt(template: str, **values: object) -> _Prompt:
    """Format a prompt template while preserving special-token spans on
    inserted values."""
    parts: list[str] = []
    for literal, field, format_spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is not None:
            assert not format_spec and conversion is None
            value = values[field]
            parts.append(value if isinstance(value, _Prompt) else format(value, ''))
    return _join_prompts(parts)


_GROUNDING_TOKENS = (
    '<｜/polygon｜>',
    '<｜polygon｜>',
    '<｜/point｜>',
    '<｜point｜>',
    '<｜/box｜>',
    '<｜box｜>',
    '<｜/ref｜>',
    '<｜ref｜>',
)
_GROUNDING_PATTERN = re.compile('|'.join(re.escape(token) for token in _GROUNDING_TOKENS))


def _assistant_content(text: str) -> _Prompt:
    # These eight grounding markers can be generated and passed back by the assistant.
    """Annotate assistant text with special spans for embedded DSML markers."""
    spans = list(text.special_spans) if isinstance(text, _Prompt) else []
    spans.extend(match.span() for match in _GROUNDING_PATTERN.finditer(text))
    return _Prompt(text, tuple(sorted(spans)))


def _strip_input_spans(value: Any) -> Any:
    """Discard caller-supplied control annotations in already-copied message
    data."""
    if isinstance(value, _Prompt):
        return str(value)
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _strip_input_spans(item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _strip_input_spans(item)
    return value


# lru_cache protects its entries but can execute a cold factory more than
# once. Avoid building a full vocabulary snapshot per concurrent request.
_snapshot_lock = Lock()


@lru_cache(maxsize=8)
def _literal_tokenizer(backend: Any, _model_vocab_size: int, _added_token_count: int,
                       tokenizer_cls=None) -> tuple[Any, dict[str, int]]:
    # Both counts are part of the cache key, so vocabulary additions invalidate the snapshot.
    # Keep up to eight backend copies (engine, VL, adapter tokenizers); never mutate caller-owned tokenizers.
    """Build a cached backend tokenizer wrapper that encodes non-special text
    literally."""
    data = json.loads(backend.to_str())
    special_ids = {token['content']: token['id'] for token in data['added_tokens']}
    data['added_tokens'] = []
    # HF batch encoding can leave these enabled. Never pad/truncate individual slices.
    data['padding'] = None
    data['truncation'] = None
    return (tokenizer_cls or type(backend)).from_str(json.dumps(data, ensure_ascii=False)), special_ids


def tokenize_prompt(prompt: str, tokenizer: Any, *, add_bos: bool = True) -> list[int]:
    """Tokenize an intact encode_messages/encode_case result with a fast
    tokenizer.

    Template markers retain their IDs; same-named text in user input and tool results is encoded as ordinary text.
    Converting or serializing the prompt to a plain ``str`` loses these boundaries and is rejected. The tokenizer is
    not modified. Accepts either a Hugging Face fast tokenizer (exposing ``backend_tokenizer``) or an LMDeploy
    ``HuggingFaceTokenizer`` wrapper (exposing ``model.backend_tokenizer``).
    """
    if not isinstance(prompt, _Prompt):
        raise TypeError('Use the intact prompt returned by encode_messages() or encode_case()')
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None:
        inner = getattr(tokenizer, 'model', None)
        backend = getattr(inner, 'backend_tokenizer', None) if inner is not None else None
    if backend is None:
        raise TypeError('tokenize_prompt requires a Hugging Face fast tokenizer')
    # Including added tokens in get_vocab_size merges the entire vocabulary on every call.
    # Model size and the small added-token table provide the same invalidation without that scan.
    # Recipe's Tokenizer.encode includes added vocabulary. Use the same
    # unpadded, literal-only snapshot for each plain segment of a rendered
    # prompt. Control spans go directly to IDs, without a second BPE pass.
    tokenizer_cls = None
    if prompt.recipe and hasattr(backend, 'token_to_id'):
        from lmdeploy.deepseek_recipe_adapter import recipe, recipe_enabled
        if recipe_enabled():
            tokenizer_cls = recipe.Tokenizer
    with _snapshot_lock:
        plain, special_ids = _literal_tokenizer(
            backend,
            backend.get_vocab_size(with_added_tokens=False),
            len(backend.get_added_tokens_decoder()),
            tokenizer_cls,
        )

    # None consumes the next literal encoding. Never concatenate across a
    # control span, even when its spelling also occurs in the literal text.
    parts: list[int | None] = []
    literals: list[str] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start > cursor:
            literals.append(prompt[cursor:start])
            parts.append(None)
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f'Tokenizer does not define control token {token!r}')
        if add_bos or start or token != bos_token:
            parts.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        literals.append(prompt[cursor:])
        parts.append(None)

    # The snapshot has no padding/truncation and is read-only across workers.
    if tokenizer_cls is not None:
        encoded_literals = (plain.encode(text) for text in literals)
    elif len(literals) >= 2 and hasattr(plain, 'encode_batch'):
        encoded_literals = (enc.ids for enc in plain.encode_batch(literals, add_special_tokens=False))
    else:
        encoded_literals = (plain.encode(text, add_special_tokens=False).ids for text in literals)
    token_ids: list[int] = []
    for part in parts:
        if part is None:
            token_ids.extend(next(encoded_literals))
        else:
            token_ids.append(part)
    return token_ids


# ============================================================
# Templates
# ============================================================

system_msg_template: str = '{content}'
user_msg_template: str = '{content}'
latest_reminder_msg_template: str = '{content}'
assistant_msg_template: str = '{reasoning}{content}{tool_calls}' + eos_token
assistant_msg_wo_eos_template: str = '{reasoning}{content}{tool_calls}'
thinking_template: str = '{reasoning_content}'

response_format_template: str = (
    '## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}'
)

tool_output_template: str = '<tool_result>{content}</tool_result>'


# ============================================================
# Utility Functions
# ============================================================

def to_json(value: Any) -> str:
    """Serialize a value to JSON string."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return json.dumps(value, ensure_ascii=True)


def tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract function definitions with namespace-qualified names."""
    functions = []
    for tool in tools:
        function = dict(tool['function'])
        if tool.get('namespace') is not None:
            function['namespace'] = tool['namespace']
        function['name'] = _tool_name_for_encoding(function)
        namespace = function.pop('namespace', None)
        if isinstance(namespace, dict) and namespace.get('description'):
            function['description'] = (
                namespace['description'] + '\n' + (function.get('description') or '')
            )
        functions.append(function)
    return functions


def _split_tool_name(name: str, namespace: str | None = None) -> tuple[str | None, str]:
    """Split a qualified name and validate any explicit namespace."""
    prefix, separator, bare_name = name.partition('::')
    if separator:
        assert namespace in (None, prefix), (
            f'Conflicting tool namespaces: {namespace} != {prefix}'
        )
        namespace, name = prefix, bare_name
    assert '::' not in name, f"Tool name must not contain '::': {name}"
    assert namespace is None or '::' not in namespace, (
        f"Tool namespace must not contain '::': {namespace}"
    )
    return namespace, name


def _tool_name_for_encoding(tool: dict[str, Any]) -> str:
    """Resolve the namespace-qualified tool name used when encoding DSML tool
    calls."""
    namespace = tool.get('namespace')
    if isinstance(namespace, dict):
        namespace = namespace['name']
    namespace, name = _split_tool_name(tool['name'], namespace)
    return name if namespace is None else f'{namespace}::{name}'


def tool_calls_from_openai_format(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-format tool calls to internal format."""
    calls = []
    for tool_call in tool_calls:
        function = tool_call['function']
        namespace, name = _split_tool_name(
            function['name'], tool_call.get('namespace') or function.get('namespace')
        )
        call = {'name': name, 'arguments': function['arguments']}
        if namespace is not None:
            call['namespace'] = namespace
        calls.append(call)
    return calls


def tool_calls_to_openai_format(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal tool calls to OpenAI format."""
    calls = []
    for tool_call in tool_calls:
        call = {
            'type': 'function',
            'function': {
                'name': tool_call['name'],
                'arguments': tool_call['arguments'],
            },
        }
        if tool_call.get('namespace') is not None:
            call['namespace'] = tool_call['namespace']
        calls.append(call)
    return calls


def decode_dsml_to_arguments(tool_name: str, tool_args: dict[str, tuple[str, str]]) -> dict[str, str]:
    """Decode DSML parameters back to a tool call dict.

    Args:
        tool_name: Name of the tool.
        tool_args: Dict mapping param_name -> (value, is_string_flag).

    Returns:
        Dict with ``"name"``, ``"arguments"`` (JSON string), and optional ``"namespace"``.
    """
    def _decode_value(key: str, value: str, string: str) -> str:
        if string == 'true':
            value = to_json(value)
        return f'{to_json(key)}: {value}'

    tool_args_json = '{' + ', '.join(
        _decode_value(k, v, string=is_str) for k, (v, is_str) in tool_args.items()
    ) + '}'
    namespace, name = _split_tool_name(tool_name)
    tool_call = {'name': name, 'arguments': tool_args_json}
    if namespace is not None:
        tool_call['namespace'] = namespace
    return tool_call


# ============================================================
# Preprocessing
# ============================================================

def merge_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge tool messages into the preceding user message using content_blocks
    format.

    DeepSeek-V4.1 does not have a standalone ``"tool"`` role; instead, tool results are encoded as ``<tool_result>``
    blocks within user messages.
    """
    merged: list[dict[str, Any]] = []

    for msg in messages:
        msg = _strip_input_spans(copy.deepcopy(msg))
        role = msg.get('role')

        if role == 'tool':
            content = msg.get('content', '')
            if msg.get('content_blocks') and not isinstance(msg.get('content'), str):
                content = msg['content_blocks']
            tool_block = {
                'type': 'tool_result',
                'tool_use_id': msg.get('tool_call_id', ''),
                'content': content,
            }
            if merged and merged[-1].get('role') == 'user' and 'content_blocks' in merged[-1]:
                merged[-1]['content_blocks'].append(tool_block)
            else:
                merged.append({
                    'role': 'user',
                    'content_blocks': [tool_block],
                })
        elif role == 'user':
            content_blocks = msg.get('content_blocks')
            if content_blocks is None:
                content = msg.get('content', '')
                content_blocks = content if isinstance(content, list) else [{'type': 'text', 'text': content}]
            if (merged and merged[-1].get('role') == 'user' and 'content_blocks' in merged[-1]
                    and merged[-1].get('task') is None):
                merged[-1]['content_blocks'].extend(content_blocks)
                if msg.get('task') is not None:
                    merged[-1]['task'] = msg['task']
            else:
                new_msg = msg
                new_msg['content_blocks'] = content_blocks
                merged.append(new_msg)
        else:
            merged.append(msg)

    return merged


def sort_tool_results_by_call_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort tool_result blocks within user messages by the order of tool_calls
    in the preceding assistant message."""
    last_tool_call_order: dict[str, int] = {}

    for msg in messages:
        role = msg.get('role')
        if role == 'assistant' and msg.get('tool_calls'):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg['tool_calls']):
                tc_id = tc.get('id') or tc.get('function', {}).get('id', '')
                if tc_id:
                    last_tool_call_order[tc_id] = idx

        elif role == 'user' and msg.get('content_blocks'):
            tool_blocks = [b for b in msg['content_blocks'] if b.get('type') == 'tool_result']
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get('tool_use_id', ''), 0),
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg['content_blocks']:
                    if block.get('type') == 'tool_result':
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg['content_blocks'] = new_blocks

    return messages


# ============================================================
# Vision Message Preprocessing
# ============================================================

def parse_tagged_text(text: str) -> str | list[dict[str, Any]]:
    """Convert ``<image>path</image>`` text into standard content blocks."""
    matches = list(IMAGE_TAG_PATTERN.finditer(text))
    remaining = IMAGE_TAG_PATTERN.sub('', text)
    if '<image>' in remaining or '</image>' in remaining:
        raise ValueError('Malformed <image>path</image> tag')
    if not matches:
        return text

    blocks: list[dict[str, Any]] = []
    cursor = 0
    for match in matches:
        if match.start() > cursor:
            blocks.append({'type': 'text', 'text': text[cursor:match.start()]})
        path = match.group(1)
        if not path:
            raise ValueError('Image path must not be empty')
        blocks.append({
            'type': 'image_url',
            'image_url': {'url': path},
        })
        cursor = match.end()
    if cursor < len(text):
        blocks.append({'type': 'text', 'text': text[cursor:]})
    return blocks


def _is_image_block(block: dict[str, Any]) -> bool:
    """Return whether a content block is an OpenAI/Anthropic/internal image."""
    return isinstance(block, dict) and block.get('type') in ('image', 'image_url')


def _extract_image(block: dict[str, Any]) -> dict[str, Any]:
    """Normalize a supported image block into an internal image record."""
    record: dict[str, Any] = {'type': 'image'}
    if block.get('type') == 'image_url':
        image_url = block.get('image_url')
        if isinstance(image_url, str):
            record['url'] = image_url
        else:
            record['url'] = (image_url or {}).get('url', '')
    else:
        for key in ('source', 'url', 'data'):
            if key in block:
                record[key] = block[key]
    if not any(record.get(key) for key in ('source', 'url', 'data')):
        raise ValueError('Image block does not contain a valid source')
    return record


def _process_image_blocks(
    blocks: list[Any], image_placeholder: str = IMAGE_PLACEHOLDER
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Replace image blocks and collect their records in one ordered
    traversal."""
    new_blocks: list[Any] = []
    images: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if _is_image_block(block):
            new_blocks.append({'type': 'text', 'text': _special(image_placeholder)})
            images.append(_extract_image(block))
        elif block.get('type') == 'tool_result' and isinstance(block.get('content'), list):
            block = copy.copy(block)
            block['content'], nested_images = _process_image_blocks(
                block['content'], image_placeholder
            )
            new_blocks.append(block)
            images.extend(nested_images)
        elif block.get('type') == 'text':
            text = block.get('text') or ''
            if IMAGE_PLACEHOLDER in text:
                raise ValueError(
                    f"Text block contains image placeholder '{IMAGE_PLACEHOLDER}': "
                    f"'{text[:100]}'. Images should be separate content blocks."
                )
            new_blocks.append(block)
        else:
            new_blocks.append(block)
    return new_blocks, images


def _validate_no_image_sp_tokens(msg: dict[str, Any]) -> None:
    """Reject user-supplied image placeholder tokens in textual fields."""
    content = msg.get('content')
    if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
        raise ValueError(
            f"Message content contains image special token '{IMAGE_PLACEHOLDER}'. "
            'Images should be provided as image content blocks.'
        )
    for key in ('reasoning_content', 'reasoning'):
        reasoning_content = msg.get(key)
        if isinstance(reasoning_content, str) and IMAGE_PLACEHOLDER in reasoning_content:
            raise ValueError(
                f"{key} contains image special token '{IMAGE_PLACEHOLDER}'"
            )


def process_image_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize image blocks and return their records in prompt order."""
    processed: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    for msg in messages:
        msg = _strip_input_spans(copy.deepcopy(msg))
        _validate_no_image_sp_tokens(msg)

        if isinstance(msg.get('content'), list) and 'content_blocks' not in msg:
            msg['content_blocks'] = msg.pop('content')

        if msg.get('content_blocks'):
            msg['content_blocks'], message_images = _process_image_blocks(
                msg['content_blocks']
            )
            images.extend(message_images)
            if not isinstance(msg.get('content'), str):
                texts = [
                    block.get('text', '')
                    for block in msg['content_blocks']
                    if isinstance(block, dict) and block.get('type') == 'text'
                ]
                msg['content'] = _join_prompts(texts, '\n\n')

        processed.append(msg)
    return processed, images


def _read_until_stop(index: int, text: str, stop: list[str]) -> tuple[int, str, str | None]:
    """Read text from index until one of the stop strings is found.

    Returns:
        Tuple of ``(new_index, content_before_stop, matched_stop_string_or_None)``.
    """
    min_pos = len(text)
    matched_stop = None

    for s in stop:
        pos = text.find(s, index)
        if pos != -1 and pos < min_pos:
            min_pos = pos
            matched_stop = s

    if matched_stop:
        content = text[index:min_pos]
        return min_pos + len(matched_stop), content, matched_stop
    content = text[index:]
    return len(text), content, None


# ============================================================
# V4.1 DSML Tag Names
# ============================================================

tool_calls_block_name: str = ' calls'
tool_call_tag_name: str = ' invoke'
tool_parameter_tag_name: str = ' parameter'

tool_call_template: str = (
    '<{dsml_token}{tool_call_tag_name} name="{name}">\n{arguments}\n</{dsml_token}{tool_call_tag_name}>'
)
tool_calls_template: str = (
    '<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>'
)


# ============================================================
# Reasoning Effort (numeric budget)
# ============================================================

REASONING_EFFORT_TEMPLATE = (
    'Reasoning Effort: {budget} '
    '(range 1-100, the higher the value, the more thorough the reasoning)\n\n'
)

REASONING_EFFORT_MAPPINGS: dict[str, int] = {
    'low': 50,
    'high': 75,
    'max': 100,
}
# Chat-completions API aliases accepted by DeepseekV41ChatTemplate (matching chat_template.jinja).
# The core encoding function remains strictly faithful to DeepSeek-V4.1's authoritative encoding.py.
REASONING_EFFORT_ALIASES: dict[str, int] = {
    'none': 75,
    'minimal': 50,
    'medium': 75,
    'xhigh': 75,
}
DEFAULT_REASONING_EFFORT = 'high'


def render_reasoning_effort(
    index: int,
    thinking_mode: str,
    effort: str | int | None,
) -> str:
    """Render the V4.1 numeric reasoning effort prefix (thinking mode, index 0
    only)."""
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    if not ((type(effort) is int and 1 <= effort <= 100) or effort in REASONING_EFFORT_MAPPINGS):
        raise ValueError(
            'Invalid reasoning effort for deepseek_v41: '
            f'{effort}, should be int within [1,100] or {list(REASONING_EFFORT_MAPPINGS)}'
        )
    if type(effort) is str:
        effort = REASONING_EFFORT_MAPPINGS[effort]
    if index == 0 and thinking_mode == 'thinking':
        return REASONING_EFFORT_TEMPLATE.format(budget=effort)
    return ''


# ============================================================
# Tools Rendering
# ============================================================

TOOLS_TEMPLATE = (
    '## Tools\n\n'
    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "
    '"<{dsml_token}{tc_block_name}>" block like the following:\n\n'
    '<{dsml_token}{tc_block_name}>\n'
    '<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">\n'
    '<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">'
    '$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>\n'
    '...\n'
    '</{dsml_token}{tool_call_tag_name}>\n'
    '<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">\n'
    '...\n'
    '</{dsml_token}{tool_call_tag_name}>\n'
    '</{dsml_token}{tc_block_name}>\n\n'
    'String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, '
    'arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
    'If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning '
    'inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.\n\n'
    'Otherwise, output directly after {thinking_end_token} with tool calls or final response.\n\n'
    '### Available Tool Schemas\n\n'
    '{tool_schemas}\n\n'
    'You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n'
)


def render_tools(tools: list[dict[str, str | dict[str, Any]]]) -> _Prompt:
    """Render tool schemas into the V4.1 system prompt format."""
    tools_json = [to_json(t) for t in tools]

    return _format_prompt(
        TOOLS_TEMPLATE,
        tool_schemas='\n'.join(tools_json),
        dsml_token=_special(dsml_token),
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=_special(thinking_start_token),
        thinking_end_token=_special(thinking_end_token),
    )


def encode_arguments_to_dsml(tool_call: dict[str, Any]) -> _Prompt:
    """Encode tool call arguments into V4.1 DSML parameter format."""
    p_dsml_template = (
        '<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">'
        '{value}</{dsml_token}{tool_parameter_tag_name}>'
    )
    p_dsml_strs: list[_Prompt] = []

    arguments = tool_call['arguments']
    if not isinstance(arguments, dict):
        # Tolerate JSON strings, including double-encoded ones.
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {'arguments': tool_call['arguments']}

    for k, v in arguments.items():
        p_dsml_strs.append(_format_prompt(
            p_dsml_template,
            dsml_token=_special(dsml_token),
            tool_parameter_tag_name=tool_parameter_tag_name,
            key=_assistant_content(str(k)),
            is_str='true' if isinstance(v, str) else 'false',
            value=_assistant_content(v if isinstance(v, str) else to_json(v)),
        ))

    return _join_prompts(p_dsml_strs, '\n')


# ============================================================
# Message Rendering
# ============================================================

def find_last_user_index(messages: list[dict[str, Any]]) -> int:
    """Find the index of the last user message.

    V4.1 supports mid-conversation system messages, which count as user messages for the purposes of the assistant
    generation header. User messages containing only tool results do not start a new turn.
    """
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get('role')
        if role == 'user' or (role == 'system' and idx > 0):
            content_blocks = messages[idx].get('content_blocks')
            if content_blocks and not any(
                block.get('type') in ('text', 'image', 'image_url')
                for block in content_blocks
            ):
                continue
            last_user_index = idx
            break
    return last_user_index


def render_message(
    index: int,
    messages: list[dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
    task: str | None = None,
) -> _Prompt:
    """Render a single message at the given index into its V4.1 encoded string
    form."""
    assert 0 <= index < len(messages)
    assert thinking_mode in ['chat', 'thinking'], f'Invalid thinking_mode `{thinking_mode}`'

    msg = messages[index]
    last_user_idx = find_last_user_index(messages)

    role = msg.get('role')
    content = msg.get('content')
    tools = msg.get('tools')
    response_format = msg.get('response_format')
    tool_calls = msg.get('tool_calls')
    reasoning_content = msg.get('reasoning_content')
    if reasoning_content is None:
        reasoning_content = msg.get('reasoning')
    wo_eos = msg['prefix'] if 'prefix' in msg else msg.get('wo_eos', False)

    if tools:
        tools = tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    # Reasoning effort prefix (thinking mode, index 0 only)
    reasoning_effort_prompt = render_reasoning_effort(index, thinking_mode, reasoning_effort)
    # System token leads the conversation when there is a reasoning effort prompt
    # or the first message is a system message.
    prompt = _special(SYSTEM_SP_TOKEN if index == 0 and (reasoning_effort_prompt or role == 'system') else '')
    prompt += reasoning_effort_prompt

    if role == 'system':
        if index > 0:
            # Mid-conversation system message
            prompt += _special(SYSTEM_SP_TOKEN)
        prompt += _format_prompt(system_msg_template, content=content or '')
        if tools:
            prompt += '\n\n' + render_tools(tools)
        if response_format:
            prompt += '\n\n' + response_format_template.format(schema=to_json(response_format))

    elif role == 'user':
        prompt += _special(USER_SP_TOKEN)

        content_blocks = msg.get('content_blocks')
        if content_blocks:
            parts: list[str] = []
            for block in content_blocks:
                block_type = block.get('type')
                if block_type == 'text':
                    parts.append(block.get('text', ''))
                elif block_type == 'tool_result':
                    tool_content = block.get('content', '')
                    if isinstance(tool_content, list):
                        text_parts: list[str] = []
                        for b in tool_content:
                            if b.get('type') == 'text':
                                text_parts.append(b.get('text', ''))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = _join_prompts(text_parts, '\n\n')
                    parts.append(_format_prompt(tool_output_template, content=tool_content))
                else:
                    parts.append(f'[Unsupported {block_type}]')
            prompt += _join_prompts(parts, '\n\n')
        else:
            prompt += content or ''

    elif role == 'latest_reminder':
        prompt += _special(LATEST_REMINDER_SP_TOKEN) + _format_prompt(
            latest_reminder_msg_template, content=content
        )

    elif role == 'tool':
        raise NotImplementedError(
            'deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()'
        )

    elif role == 'assistant':
        thinking_part: str = ''
        tc_content: str = ''

        if tool_calls:
            tc_list = [
                _format_prompt(
                    tool_call_template,
                    dsml_token=_special(dsml_token),
                    tool_call_tag_name=tool_call_tag_name,
                    name=_tool_name_for_encoding(tc),
                    arguments=encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content = '\n\n' + _format_prompt(
                tool_calls_template,
                dsml_token=_special(dsml_token),
                tool_calls=_join_prompts(tc_list, '\n'),
                tc_block_name=tool_calls_block_name,
            )

        summary_content = _assistant_content(content or '')
        rc = _assistant_content(reasoning_content or '')

        prev_has_task = index - 1 >= 0 and messages[index - 1].get('task') is not None
        open_reasoning_prefix = (
            wo_eos
            and index == len(messages) - 1
            and not summary_content
            and not tc_content
        )

        if thinking_mode == 'thinking' and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = _format_prompt(thinking_template, reasoning_content=rc)
                if not open_reasoning_prefix:
                    thinking_part += _special(thinking_end_token)
            else:
                thinking_part = ''

        if wo_eos:
            prompt += _format_prompt(
                assistant_msg_wo_eos_template,
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += _format_prompt(
                assistant_msg_template.replace(eos_token, '{eos}'),
                eos=_special(eos_token),
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
    else:
        raise NotImplementedError(f'Unknown role: {role}')

    # Append transition tokens based on what follows
    if index + 1 < len(messages) and messages[index + 1].get('role') not in ['assistant', 'latest_reminder']:
        return prompt

    task = task if task is not None else messages[index].get('task')
    if task is not None:
        if task not in VALID_TASKS or role != 'user':
            raise ValueError('A DeepSeek quick instruction requires a supported task on the final user turn')
        task_sp_token = DS_TASK_SP_TOKENS[task]

        if task != 'action':
            prompt += _special(task_sp_token)
        else:
            prompt += _special(ASSISTANT_SP_TOKEN)
            prompt += _special(thinking_end_token if thinking_mode != 'thinking' else thinking_start_token)
            prompt += _special(task_sp_token)

    elif role == 'user' or (role == 'system' and index > 0):
        prompt += _special(ASSISTANT_SP_TOKEN)
        if not drop_thinking and thinking_mode == 'thinking':
            prompt += _special(thinking_start_token)
        elif drop_thinking and thinking_mode == 'thinking' and index >= last_user_idx:
            prompt += _special(thinking_start_token)
        else:
            prompt += _special(thinking_end_token)

    return prompt


# ============================================================
# Main Encoding Function
# ============================================================

def _drop_thinking_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop reasoning_content and non-essential messages before the last user
    message."""
    last_user_idx = find_last_user_index(messages)
    result = []
    keep_roles = {'user', 'system', 'tool', 'latest_reminder', 'direct_search_results'}

    for idx, msg in enumerate(messages):
        role = msg.get('role')
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == 'assistant':
            msg = copy.copy(msg)
            msg.pop('reasoning_content', None)
            msg.pop('reasoning', None)
            result.append(msg)

    return result


def _resolve_task_target_index(messages: list[dict[str, Any]], task: str, *, context_len: int) -> int:
    """Validate an explicit quick-instruction task and return its target user
    message index."""
    if task not in VALID_TASKS or not messages:
        raise ValueError('A DeepSeek quick instruction requires a supported task on the final user turn')
    target_idx = len(messages) - 1
    last = messages[target_idx]
    if last.get('role') == 'assistant' and not last.get('tool_calls'):
        wo_eos = last['prefix'] if 'prefix' in last else last.get('wo_eos', False)
        if wo_eos and target_idx > 0:
            target_idx -= 1
    if messages[target_idx].get('role') != 'user':
        raise ValueError('A DeepSeek quick instruction requires a supported task on the final user turn')
    if target_idx < context_len and messages[target_idx].get('task') != task:
        raise ValueError('Cannot change quick-instruction task on a user turn already rendered in context')
    return target_idx


def _apply_tail_task(messages: list[dict[str, Any]], task: str | None, *, context_len: int = 0) -> list[dict[str, Any]]:
    """Return a shallow copy of ``messages`` with ``task`` attached to the
    final user turn."""
    if task is None:
        return messages
    target_idx = _resolve_task_target_index(messages, task, context_len=context_len)
    updated = list(messages)
    updated[target_idx] = {**updated[target_idx], 'task': task}
    return updated


def _encode_messages_text(
    messages: list[dict[str, Any]],
    thinking_mode: str,
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | int | None = None,
    task: str | None = None,
) -> _Prompt:
    """Encode preprocessed (text-only) messages into the V4.1 prompt format."""
    context = context if context else []

    full_messages = _apply_tail_task(context + messages, task, context_len=len(context))

    prompt = _special(bos_token if add_default_bos_token and len(context) == 0 else '')

    # Resolve drop_thinking: if any message has tools defined, don't drop thinking
    effective_drop_thinking = drop_thinking
    if any(m.get('tools') for m in full_messages):
        effective_drop_thinking = False

    if thinking_mode == 'thinking' and effective_drop_thinking:
        full_messages = _drop_thinking_messages(full_messages)
        num_to_render = len(full_messages) - len(_drop_thinking_messages(context))
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(messages)
        context_len = len(context)

    for idx in range(num_to_render):
        prompt += render_message(
            idx + context_len,
            full_messages,
            thinking_mode=thinking_mode,
            drop_thinking=effective_drop_thinking,
            reasoning_effort=reasoning_effort,
        )

    return prompt


def encode_messages(
    messages: list[dict[str, Any]],
    thinking_mode: str,
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | int | None = None,
    return_multi_modal_data: bool = False,
    task: str | None = None,
) -> Any:
    """Encode text or multimodal messages into the DeepSeek-V4.1 prompt format.

    Text-only calls return a ``str`` subclass carrying template control-token spans for :func:`tokenize_prompt`. When
    ``return_multi_modal_data`` is true, the result is ``(prompt, media_data)``.
    """
    # Validate before merging can discard message-level textual fields or collapse tool turns into user turns.
    raw_full = (context or []) + messages
    for msg in raw_full:
        _validate_no_image_sp_tokens(msg)
    if task is not None:
        _resolve_task_target_index(raw_full, task, context_len=len(context) if context else 0)

    # Collect images only after tool results are in their final prompt order.
    context = merge_tool_messages(context or [])
    messages = merge_tool_messages(messages)
    messages = sort_tool_results_by_call_order(context + messages)[len(context):]
    processed_context, _ = process_image_messages(context) if context else ([], [])
    processed_messages, images = process_image_messages(messages)
    prompt = _encode_messages_text(
        processed_messages,
        thinking_mode=thinking_mode,
        context=processed_context if processed_context else None,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
        reasoning_effort=reasoning_effort,
        task=task,
    )
    if return_multi_modal_data:
        return prompt, {'images': images}
    return prompt


def load_cases(input_file: str) -> list[dict[str, Any]]:
    """Load one or more OpenAI-format conversation cases from JSON."""
    with open(input_file, encoding='utf-8') as file:
        data = json.load(file)
    if isinstance(data, dict):
        data = [data]
    elif data and isinstance(data[0], dict) and 'role' in data[0]:
        data = [{'messages': data}]

    cases = []
    for case in data:
        messages = copy.deepcopy(case['messages'])
        if 'tools' in case:
            if not messages:
                raise ValueError('A case with tools must contain at least one message')
            messages[0]['tools'] = case['tools']
        cases.append({
            'messages': messages,
            'context': case.get('context'),
            'thinking_mode': case.get('thinking_mode'),
            'reasoning_effort': case.get('reasoning_effort'),
        })
    return cases


def encode_case(
    case: dict[str, Any], thinking_mode: str
) -> tuple[_Prompt, list[dict[str, Any]]]:
    """Encode one JSON case and return its current-turn image records."""
    prompt, media_data = encode_messages(
        case['messages'],
        thinking_mode=case.get('thinking_mode') or thinking_mode,
        context=case.get('context'),
        reasoning_effort=case.get('reasoning_effort'),
        return_multi_modal_data=True,
    )
    return prompt, media_data['images']


# ============================================================
# Parsing (Decoding model output)
# ============================================================

def parse_tool_calls(index: int, text: str) -> tuple[int, str | None, list[dict[str, str]]]:
    """Parse V4.1 DSML tool calls from text starting at the given index.

    Returns:
        Tuple of ``(new_index, last_stop_token, list_of_tool_call_dicts)``.
    """
    tool_calls: list[dict[str, Any]] = []
    stop_token = None
    tool_calls_end_token = f'</{dsml_token}{tool_calls_block_name}>'
    tool_call_start_token = f'<{dsml_token}{tool_call_tag_name}'
    tool_call_end_token = f'</{dsml_token}{tool_call_tag_name}'
    tool_parameter_start_token = f'<{dsml_token}{tool_parameter_tag_name}'
    tool_parameter_end_token = f'/{dsml_token}{tool_parameter_tag_name}'

    while index < len(text):
        index, sep, stop_token = _read_until_stop(index, text, [tool_call_start_token, tool_calls_end_token])
        if sep != '>\n':
            raise ValueError(f"Tool call format error: expected '>\\n' but got '{sep}'")

        if stop_token == tool_calls_end_token:
            break

        if stop_token is None:
            raise ValueError('Missing special token in tool calls')

        index, tool_name_content, stop_token = _read_until_stop(
            index, text, [tool_parameter_start_token, tool_call_end_token]
        )

        p_tool_name = re.findall(r'^\s*name="(.*?)">\n$', tool_name_content, flags=re.DOTALL)
        if len(p_tool_name) != 1:
            raise ValueError(f"Tool name format error: '{tool_name_content}'")
        tool_name = p_tool_name[0]

        tool_args: dict[str, tuple[str, str]] = {}
        while stop_token == tool_parameter_start_token:
            index, param_content, stop_token = _read_until_stop(index, text, [tool_parameter_end_token])

            param_kv = re.findall(r'^ name="(.*?)" string="(true|false)">(.*?)<$', param_content, flags=re.DOTALL)
            if len(param_kv) != 1:
                raise ValueError(f"Parameter format error: '{param_content}'")
            param_name, string, param_value = param_kv[0]

            if param_name in tool_args:
                raise ValueError(f"Duplicate parameter name: '{param_name}'")
            tool_args[param_name] = (param_value, string)

            index, content, stop_token = _read_until_stop(
                index, text, [tool_parameter_start_token, tool_call_end_token]
            )
            if content != '>\n':
                raise ValueError(f"Parameter format error: expected '>\\n' but got '{content}'")

        tool_call = decode_dsml_to_arguments(tool_name=tool_name, tool_args=tool_args)
        tool_calls.append(tool_call)

    return index, stop_token, tool_calls


def parse_message_from_completion_text(text: str, thinking_mode: str) -> dict[str, Any]:
    """Parse a model completion text into a structured assistant message (V4.1
    format).

    Returns:
        Dict with keys ``"role"``, ``"content"``, ``"reasoning_content"``, ``"tool_calls"``. ``tool_calls`` are in
        OpenAI format.
    """
    summary_content, reasoning_content, tool_calls = '', '', []
    index, stop_token = 0, None
    tool_calls_start_token = f'\n\n<{dsml_token}{tool_calls_block_name}'

    is_thinking = thinking_mode == 'thinking'
    is_tool_calling = False

    if is_thinking:
        index, content_delta, stop_token = _read_until_stop(index, text, [thinking_end_token, tool_calls_start_token])
        reasoning_content = content_delta
        assert stop_token == thinking_end_token, 'Invalid thinking format: missing </think>'

    index, content_delta, stop_token = _read_until_stop(index, text, [eos_token, tool_calls_start_token])
    summary_content = content_delta
    if stop_token == tool_calls_start_token:
        is_tool_calling = True
    else:
        assert stop_token == eos_token, 'Invalid format: missing EOS token'

    if is_tool_calling:
        index, stop_token, tool_calls = parse_tool_calls(index, text)

        index, tool_ends_text, stop_token = _read_until_stop(index, text, [eos_token])
        assert not tool_ends_text, 'Unexpected content after tool calls'

    assert len(text) == index and stop_token in [eos_token, None], 'Unexpected content at end'

    for sp_token in [bos_token, eos_token, thinking_start_token, thinking_end_token, dsml_token]:
        assert sp_token not in summary_content and sp_token not in reasoning_content, \
            f"Unexpected special token '{sp_token}' in content"

    return {
        'role': 'assistant',
        'content': summary_content,
        'reasoning_content': reasoning_content,
        'tool_calls': tool_calls_to_openai_format(tool_calls),
    }
