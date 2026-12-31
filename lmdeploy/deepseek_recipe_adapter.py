# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek V4/V4.1 conventions for the official deepseek-recipe package.

Install the optional package with ``pip install deepseek-recipe``.
Set LMDEPLOY_USE_DEEPSEEK_RECIPE=0 to select the Python templates and default parser.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any

from lmdeploy import deepseek_v41_encoding as v41

try:
    import deepseek_recipe as recipe
except ImportError:
    recipe = None

MODEL_NAMES = {'dsv41': 'DeepSeek-V4.1-Flash', 'dsv4': 'DeepSeek-V4-Pro'}
BUDGET_TIER = 'high'
BUDGET_LINE = 'Reasoning Effort: 75'


def recipe_enabled() -> bool:
    """Check the switch at dispatch time, including after server/module
    initialization."""
    return (recipe is not None and hasattr(recipe, 'DeepseekV41Encoding')
            and os.getenv('LMDEPLOY_USE_DEEPSEEK_RECIPE', '').strip().lower() not in ('0', 'false', 'off', 'no'))


def special_tokens():
    """Return DeepSeek recipe special-token definitions with V4.1 image
    placeholder."""
    return recipe.SpecialTokens(image=v41.IMAGE_PLACEHOLDER)


@lru_cache(maxsize=8)
def _decoder(backend, _model_size, _added_count):
    # A bounded snapshot per fast tokenizer, shared by every stream and both model versions.
    """Build a cached DeepSeek recipe tokenizer from a HuggingFace backend."""
    return recipe.Tokenizer.from_str(backend.to_str())


def recipe_tokenizer(backend):
    """Return the cached DeepSeek recipe tokenizer matching the given
    backend."""
    return _decoder(backend, backend.get_vocab_size(with_added_tokens=False), len(backend.get_added_tokens_decoder()))


def thinking_enabled(options: dict) -> bool:
    """Determine whether thinking mode is enabled in the request options."""
    mode = options.get('thinking_mode')
    if mode is not None:
        return mode == 'thinking'
    thinking = options.get('thinking')
    if isinstance(thinking, dict):
        return thinking.get('type') == 'enabled'
    return bool(options.get('enable_thinking') if thinking is None else thinking)


def resolve_effort(spec: str, value) -> tuple[str | None, int | None]:
    """Parse a reasoning effort specification into a named level or token
    budget."""
    if isinstance(value, str):
        value = value.strip()
        if re.fullmatch(r'\d+(\.\d+)?', value):
            value = float(value) if '.' in value else int(value)
    if isinstance(value, (int, float)):
        if spec != 'dsv41':
            raise ValueError('DeepSeek-V4 requires a named reasoning_effort')
        if type(value) is int and 1 <= value <= 100:
            return BUDGET_TIER, value
        if type(value) is float and 0 <= value <= 0.99:
            return BUDGET_TIER, max(1, round(value * 100))
        raise ValueError('reasoning_effort must be an integer in [1, 100] or a float in [0, 0.99]')
    # Conversation accepts four tiers. V4's historical "max" instruction is
    # called "high" in deepseek-recipe. "ultra" requests its highest tier.
    aliases = {'minimal': 'low', 'medium': 'high', 'none': None, 'ultra': 'max'}
    if spec == 'dsv4':
        aliases['max'] = 'high'
    return aliases.get(value, value), None


def as_dict(value):
    """Convert a Pydantic model or plain value into a dictionary
    representation."""
    if not hasattr(value, 'model_dump'):
        return value
    data = value.model_dump(exclude_none=True, by_alias=True)
    if getattr(value, 'defer_loading', False):
        data['defer_loading'] = True
    return data


def _function(entry, field):
    """Extract and validate a named function field from a tool specification
    entry."""
    func = entry.get('function') if isinstance(entry, dict) else None
    if not isinstance(func, dict) or not isinstance(func.get('name'), str) or not func['name'].strip():
        raise ValueError(f'{field} must specify a non-empty function.name')
    if entry.get('type', 'function') != 'function':
        raise ValueError(f'{field} must be a function')
    namespace = entry.get('namespace', func.get('namespace'))
    if isinstance(namespace, dict):
        namespace = namespace.get('name', '')
    if namespace is not None and (not isinstance(namespace, str) or not namespace or '::' in namespace):
        raise ValueError(f'Invalid namespace in {field}')
    prefix, sep, name = func['name'].partition('::')
    if sep and (not name or '::' in name or namespace not in (None, prefix)):
        raise ValueError(f'Invalid qualified function name in {field}')
    return func


def _allowed_names(choice):
    """Extract the set of explicitly allowed tool names from a tool-choice
    payload."""
    if not isinstance(choice, dict):
        return None
    if 'allowed_tools' not in choice:
        return {_function(choice, 'tool_choice')['name']}
    allowed = choice['allowed_tools']
    if not isinstance(allowed, dict) or not isinstance(allowed.get('tools'), list) or not allowed['tools']:
        raise ValueError('allowed_tools must contain a non-empty tools list')
    return {_function(item, 'allowed_tools entry')['name'] for item in allowed['tools']}


def validate_messages(messages, choice):
    """Validate untyped OpenAI fields before normalization and media
    routing."""
    _allowed_names(as_dict(choice))
    if not isinstance(messages, (tuple, list)):
        raise ValueError('messages must be a list')
    for msg in messages:
        if not isinstance(msg, dict) or not isinstance(msg.get('role'), str) or not msg['role']:
            raise ValueError('Each message must be an object with a role')
        content = msg.get('content')
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError('Message content must be text, a list of blocks or null')
        blocks = content if isinstance(content, list) else ()
        for block in blocks:
            if not isinstance(block, dict) or not isinstance(block.get('type'), str) or not block['type']:
                raise ValueError('Each content block must be an object with a type')
            if block['type'] == 'text':
                text = block.get('text')
                # The raw-ID VL route places the supplied IDs in a text block.
                if not isinstance(text, str) and not (isinstance(text, list) and all(type(t) is int for t in text)):
                    raise ValueError('Invalid text content block')
                if v41.IMAGE_PLACEHOLDER in text:
                    raise ValueError('Use image blocks instead of literal image placeholders')
        if isinstance(content, str) and v41.IMAGE_PLACEHOLDER in content:
            raise ValueError('Use image blocks instead of literal image placeholders')
        calls = msg.get('tool_calls')
        if calls is not None:
            if not isinstance(calls, list):
                raise ValueError('tool_calls must be a list')
            for call in calls:
                func = _function(call, 'tool_calls entry')
                if not isinstance(func.get('arguments', {}), (str, dict)):
                    raise ValueError('Tool call arguments must be an object or a JSON string')
                for call_id in (call.get('id'), func.get('id')):
                    if call_id is not None and not isinstance(call_id, str):
                        raise ValueError('Tool call ID must be a string')
        if msg.get('tool_call_id') is not None and not isinstance(msg['tool_call_id'], str):
            raise ValueError('tool_call_id must be a string')


def _functions(tools, choice):
    """Yield normalized tool function definitions permitted by the tool
    choice."""
    if choice == 'none':
        return
    allowed = _allowed_names(choice)
    if tools is not None and not isinstance(tools, (list, tuple)):
        raise ValueError('tools must be a list')
    for tool in tools or ():
        tool = as_dict(tool)
        if isinstance(tool, dict) and 'function' not in tool:
            tool = {'function': tool}
        _function(tool, 'tool')
        func, = v41.tools_from_openai_format([tool])
        if allowed is None or func['name'] in allowed:
            yield {**func, 'defer_loading': tool.get('defer_loading', func.get('defer_loading', False))}


def resolve_tools(spec, tools, choice, messages):
    """Resolve visible schemas and the turn at which each deferred tool
    loads."""
    choice = as_dict(choice)
    declared = {f['name']: f for f in _functions(tools, choice)}
    updates = {}
    for i, msg in enumerate(messages):
        if msg['role'] not in ('system', 'developer'):
            continue
        for func in _functions(msg.get('tools'), choice):
            name = func['name']
            schema = {**declared.get(name, {}), **func}
            # V4 renders all tools up front. V4.1 emits the schema at load time.
            schema['defer_loading'] = spec == 'dsv41' and i > 0
            declared[name] = schema
            if schema['defer_loading']:
                updates.setdefault(i, []).append(schema)
    if spec == 'dsv4':
        for func in declared.values():
            func['defer_loading'] = False
    return declared, updates


def _definition(func):
    """Convert an OpenAI-style function dictionary into a recipe
    ToolDefinition."""
    return recipe.ToolDefinition(func['name'], description=func.get('description'),
                                 parameters=func.get('parameters') or {}, strict=func.get('strict'),
                                 defer_loading=func['defer_loading'])


def _call(call):
    """Convert an OpenAI-style assistant tool-call payload into a recipe
    ToolCall."""
    func = call['function']
    name = v41._tool_name_for_encoding({**func, 'namespace': call.get('namespace') or func.get('namespace')})
    args = func.get('arguments', {})
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False, separators=(',', ':'))
    return recipe.ToolCall(call.get('id') or func.get('id') or '', name, args)


def _image_record(block):
    """Extract an image reference record from a multimodal message content
    block."""
    kind = block['type']
    value = block.get(kind, block)
    if isinstance(value, dict):
        return v41._extract_image({**value, 'type': 'image'})
    key = 'url' if isinstance(value, str) and kind != 'image_data' else 'data'
    return {'type': 'image', key: value}


def expand_image_tags(messages):
    """Expand only fully paired, nonempty inline images in user/tool strings.

    Explicit text blocks and malformed HTML/XML examples stay literal.
    """
    result = list(messages)
    for i, msg in enumerate(messages):
        content = msg.get('content')
        if msg['role'] not in ('user', 'tool') or not isinstance(content, str) or '<image>' not in content:
            continue
        before, *pairs = content.split('<image>')
        if '</image>' in before:
            continue
        for pair in pairs:
            src, close, after = pair.partition('</image>')
            if not close or not src.strip() or '</image>' in after:
                break
        else:
            result[i] = {**msg, 'content': v41.parse_tagged_text(content)}
    return result


def _content(content, images):
    """Use opaque references even for URLs so paths and PIL objects round-trip
    unchanged."""
    if isinstance(content, str):
        content = [{'type': 'text', 'text': content}]
    parts, sources = [], []
    for block in content or ():
        if block['type'] in ('image', 'image_data', 'image_url'):
            url = f'lmdeploy-img://{len(images)}'
            images[url] = _image_record(block)
            sources.append(recipe.UrlImageSource(url))
            parts.append(v41.IMAGE_PLACEHOLDER)
        elif block['type'] == 'text':
            text = block.get('text') or ''
            if not isinstance(text, str):
                raise ValueError('Expected a string in text content block')
            parts.append(text)
        else:
            raise ValueError(f'Unsupported DeepSeek content block: {block["type"]}')
    return '\n\n'.join(parts), sources


def _reasoning(msg):
    """Extract reasoning text from a message using reasoning or
    reasoning_content."""
    return msg.get('reasoning') if msg.get('reasoning') is not None else msg.get('reasoning_content')


def generation_tail(messages, options):
    """Resolve the same continuation and quick instruction for the renderer and
    parser."""
    last = messages[-1] if messages else {}
    continued = None
    if last.get('role') == 'assistant' and not last.get('tool_calls'):
        if last.get('prefix', last.get('wo_eos', options.get('continue_final_message', True))):
            continued = last
            last = messages[-2] if len(messages) > 1 else {}
    task = options.get('task') or last.get('task')
    if task is not None and (task not in v41.DS_TASK_SP_TOKENS or last.get('role') != 'user'):
        raise ValueError('A DeepSeek quick instruction requires a supported task on the final user turn')
    return task, continued


def thinking_stage(thinking, task, continued):
    """Return the initial recipe thinking stage for the requested task mode."""
    if not thinking or task not in (None, 'action'):
        return None
    stage = recipe.ThinkingInitialStage
    if continued is not None:
        if task or _content(continued.get('content'), {})[0]:
            return stage.ContentContinuation
        if _reasoning(continued):
            return stage.ReasoningContinuation
    return stage.ReasoningStart


def _message(msg, images, updates, *, prefix, thinking):
    """Convert an OpenAI chat message dictionary into a DeepSeek recipe
    message."""
    role = msg['role']
    content, sources = _content(msg.get('content'), images)
    if role == 'assistant':
        if sources:
            raise ValueError('Assistant messages cannot contain images')
        # An empty list renders an empty DSML block on V4.
        calls = [_call(c) for c in msg.get('tool_calls') or ()]
        # Match ConversionOptions.FillEmpty. V4 distinguishes absent reasoning
        # (chat mode) from an empty reasoning turn (thinking mode).
        reasoning = (_reasoning(msg) or '') if thinking else None
        return recipe.AssistantMessage(content, reasoning, calls or None, prefix=prefix)
    media = dict(image_sources=sources, image_token=v41.IMAGE_PLACEHOLDER)
    if role in ('system', 'developer'):
        return recipe.SystemMessage(content, tools=[_definition(f) for f in updates], **media)
    if role == 'tool':
        return recipe.ToolMessage(content, msg.get('tool_call_id'), **media)
    if role == 'user':
        return recipe.UserMessage(content, **media)
    raise ValueError(f'Unsupported DeepSeek role: {role}')


def _prompt(rendered, *, add_bos, budget, task, prefix):
    """Assemble the final rendered prompt and special-token spans from recipe
    output."""
    text, spans = rendered.prompt, rendered.special_ranges
    if budget is not None:
        # Only rewrite the template's first line, never a matching string in user text.
        start = len(v41.bos_token + v41.SYSTEM_SP_TOKEN)
        if not text.startswith(BUDGET_LINE, start):
            raise ValueError('Missing DeepSeek-V4.1 reasoning effort header')
        replacement = f'Reasoning Effort: {budget}'
        text = text.replace(BUDGET_LINE, replacement, 1)
        shift = len(replacement) - len(BUDGET_LINE)
        spans = [(a + shift, b + shift) if a > start else (a, b) for a, b in spans]
    if not add_bos and text.startswith(v41.bos_token):
        n = len(v41.bos_token)
        text = text[n:]
        spans = [(a - n, b - n) for a, b in spans if a >= n]
    if task:
        if len(spans) < 2 or text[slice(*spans[-2])] != v41.ASSISTANT_SP_TOKEN:
            raise ValueError('Missing DeepSeek task generation header')
        if task != 'action':
            text, spans = text[:spans[-2][0]], spans[:-2]
        token = v41.DS_TASK_SP_TOKENS[task]
        spans.append((len(text), len(text) + len(token)))
        text += token + prefix
    prompt = v41._Prompt(text, tuple(spans))
    prompt.recipe = True
    return prompt


def render_prompt(spec: str, messages: list[dict], add_bos: bool, options: dict) -> Any:
    """Return None for legacy LMDeploy formats outside the recipe conversation
    model."""
    if not recipe_enabled() or options.get('context') or options.get('drop_thinking') is False:
        return None
    validate_messages(messages, options.get('tool_choice'))
    for msg in messages:
        if ('content_blocks' in msg or msg.get('role') == 'latest_reminder' or msg.get('response_format')
                or (isinstance(msg.get('content'), list)
                    and any(b.get('type') == 'tool_result' for b in msg['content']))):
            return None
    if messages and messages[-1].get('role') == 'assistant' and messages[-1].get('wo_eos') is False:
        return None

    if spec == 'dsv41' and not options.get('_recipe_images_expanded'):
        messages = expand_image_tags(messages)
    thinking = thinking_enabled(options)
    tier, budget = resolve_effort(spec, options.get('reasoning_effort'))
    task, continued = generation_tail(messages, options)
    prefix = ''
    if task and continued:
        prefix, _ = _content(continued.get('content'), {})
        messages = messages[:-1]
    declared, updates = resolve_tools(spec, options.get('tools'), options.get('tool_choice'), messages)
    images = {}
    # Construct native messages directly. The Chat Completions wire validator
    # rejects qualified names, local image URLs and repeated deferred definitions.
    history = [
        _message(msg, images, updates.get(i, ()), prefix=msg is continued, thinking=thinking)
        for i, msg in enumerate(messages)
    ]
    fmt = as_dict(options.get('response_format')) or {}
    schema = {}
    if fmt.get('type') == 'json_schema':
        schema = fmt.get('json_schema') or {}
    conversation = recipe.Conversation(
        history, thinking_mode=thinking, reasoning_effort=tier, tools=[_definition(f) for f in declared.values()],
        response_format='json_object' if fmt.get('type') == 'json_object' else 'text',
        response_schema=schema.get('schema', schema.get('json_schema')))
    encoding = recipe.DeepseekV41Encoding() if spec == 'dsv41' else recipe.DeepseekV4Encoding()
    rendered = encoding.with_special_tokens(special_tokens()).render_conversation(conversation)
    prompt = _prompt(rendered, add_bos=add_bos, budget=budget if thinking else None, task=task, prefix=prefix)
    if options.get('return_multi_modal_data'):
        return prompt, {'images': [images[source.url] for source in rendered.image_sources]}
    return prompt
