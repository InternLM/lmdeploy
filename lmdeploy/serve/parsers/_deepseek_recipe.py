# Copyright (c) OpenMMLab. All rights reserved.
"""Token-ID response parsing with the official deepseek-recipe
StreamProcessor."""
from __future__ import annotations

import json
from itertools import chain

import shortuuid

from lmdeploy import deepseek_recipe_adapter as adapter
from lmdeploy.deepseek_recipe_adapter import recipe
from lmdeploy.deepseek_v41_encoding import dsml_token, thinking_end_token
from lmdeploy.serve.openai.protocol import AllowedToolChoice, DeltaMessage, DeltaToolCall, Tool, ToolChoice
from lmdeploy.tokenizer import _incomplete_utf8_chars

from .reasoning_parser import DeepSeekV4ReasoningParser, DeepSeekV41ReasoningParser
from .response_parser import ResponseParser, ResponseParserManager, normalize_chat_request
from .tool_parser import DeepSeekV4ToolParser, DeepSeekV41ToolParser, ToolParser
from .tool_parser.deepseek_tool_constraints import constrain_token_id_boundaries


@ResponseParserManager.register_module('deepseek-recipe')
class DeepSeekRecipeResponseParser(ResponseParser):
    """ResponseParser integrating official deepseek-recipe streaming decode."""
    supports_required_tool_choice = True
    requires_output_chunks = True
    requires_finish_reason = True
    match_content_stop = True
    reasoning_parser_cls = None
    tool_parser_cls = None

    @classmethod
    def set_parsers(cls, reasoning_parser_name=None, tool_parser_name=None, tokenizer=None, model_arch=None):
        """Bind tokenizer and parser settings onto the recipe response parser
        class."""
        cls.tokenizer = tokenizer
        cls._backend = tokenizer.backend_tokenizer
        cls._control_ids = frozenset(cls._backend.get_added_tokens_decoder())
        cls.reasoning_parser_name = reasoning_parser_name
        cls.tool_parser_name = tool_parser_name
        if model_arch is None:
            v4 = 'deepseek-v4' in (reasoning_parser_name, tool_parser_name)
        else:
            v4 = model_arch in ('DeepseekV4ForCausalLM', 'deepseek-v4')
        cls.spec = 'dsv4' if v4 else 'dsv41'
        cls.separate_reasoning = reasoning_parser_name is not None
        cls.parse_tool_calls_enabled = tool_parser_name is not None
        reasoning_cls = DeepSeekV4ReasoningParser if v4 else DeepSeekV41ReasoningParser
        tool_cls = DeepSeekV4ToolParser if v4 else DeepSeekV41ToolParser
        cls.reasoning_parser_cls = reasoning_cls if cls.separate_reasoning else None
        cls.tool_parser_cls = tool_cls if cls.parse_tool_calls_enabled else None

    @classmethod
    def render_tools(cls, request):
        """Render request tools unless tool_choice explicitly disables tool
        calling."""
        if request.tool_choice == 'none':
            return None
        tools = super().render_tools(request)
        deferred = {tool.function.name for tool in request.tools or () if tool.defer_loading}
        for func in tools or ():
            if func['name'] in deferred:
                func['defer_loading'] = True
        return tools

    def __init__(self, request):
        super().__init__(request)
        self.tool_parser = self.tool_parser_cls() if self.tool_parser_cls else None
        choice = request.tool_choice
        adapter.validate_messages(request.messages, choice)
        mandatory = (choice == 'required' or isinstance(choice, ToolChoice)
                     or isinstance(choice, AllowedToolChoice) and choice.allowed_tools.mode == 'required')
        options = dict(request.chat_template_kwargs or {})
        if options.get('enable_thinking') is None:
            options['enable_thinking'] = request.enable_thinking
        # An omitted tool_choice defaults to 'none' when only system messages declare tools.
        if choice == 'none' and 'tool_choice' not in request.model_fields_set and any(
                m.get('tools') for m in request.messages):
            choice = 'auto'
            request = request.model_copy(update={'tool_choice': choice})
        options['tool_choice'] = adapter.as_dict(choice)
        tools = self.render_tools(request)
        declared, updates = adapter.resolve_tools(self.spec, tools, choice, request.messages)
        loaded = {func['name'] for group in updates.values() for func in group}
        self._callable_names = frozenset(name for name, func in declared.items()
                                         if not func['defer_loading'] or name in loaded)
        request = normalize_chat_request(request)
        fmt = (request.response_format or {}).get('type')
        if not mandatory and fmt in ('json_object', 'json_schema', 'regex_schema'):
            # LMDeploy's guided decoder constrains the very first generated token.
            options.update(thinking_mode='chat', thinking=False, enable_thinking=False)
        json_output = not mandatory and fmt in ('json_object', 'json_schema')
        if mandatory:
            options.pop('response_format', None)
        elif json_output:
            options['response_format'] = request.response_format
        messages = request.messages
        if self.spec == 'dsv41':
            messages = adapter.expand_image_tags(messages)
            options['_recipe_images_expanded'] = True
        self.request = request.model_copy(update={
            'messages': messages, 'tools': tools, 'chat_template_kwargs': options,
        })
        task, continued = adapter.generation_tail(request.messages, options)
        stage = adapter.thinking_stage(adapter.thinking_enabled(options), task, continued)
        self._counting = stage is not None and stage.starts_in_reasoning()
        self.reasoning_tokens = 0 if self.separate_reasoning else None
        if mandatory:
            grammar = self._tool_grammar(choice, task, declared)
            self.request = self.request.model_copy(update={'response_format': grammar})

        self._end_think = self._backend.token_to_id(thinking_end_token)
        self._dsml = self._backend.token_to_id(dsml_token)
        self._call_indices: dict[int, int] = {}
        self._pending_ids: list[int] = []
        self._in_tool = False
        self._pending_separator = False
        self._finished = False
        self._skip_special_tokens = request.skip_special_tokens is not False
        self._literal_output = ((not mandatory and fmt == 'regex_schema')
                                or not (self.separate_reasoning or self.parse_tool_calls_enabled))
        if self._literal_output:
            return
        parsing = recipe.ParsingOptions(
            parse_tool_calls=self.parse_tool_calls_enabled and not task,
            parse_json_output=json_output, thinking_initial_stage=stage, special_tokens=adapter.special_tokens())
        version = recipe.ModelVersion.DeepseekV4Pro if self.spec == 'dsv4' else recipe.ModelVersion.DeepseekV41Flash
        framing = recipe.ConversationRequest(recipe.Conversation(), version)
        generator = recipe.ChatCompletionRequest.chunk_generator(framing, '', adapter.MODEL_NAMES[self.spec])
        self._processor = recipe.StreamProcessor(generator, parsing, adapter.recipe_tokenizer(self._backend))

    def _tool_grammar(self, choice, task, declared):
        """Build structural tag grammar constraints for required tool
        choices."""
        if not self.tool_parser or not self._callable_names or task:
            raise ValueError('Mandatory tool_choice requires a tool parser and at least one callable tool')
        selected = [Tool(function=func) for name, func in declared.items() if name in self._callable_names]
        try:
            if isinstance(choice, ToolChoice):
                grammar = self.tool_parser.build_named_response_format(selected, choice, reasoning=self._counting)
            else:
                grammar = self.tool_parser.build_required_response_format(selected, reasoning=self._counting)
            if not grammar or grammar.get('type') != 'structural_tag':
                raise ValueError('Missing structural_tag')
            grammar = constrain_token_id_boundaries(grammar, self._backend)
        except Exception as exc:
            raise ValueError(f'Cannot build DeepSeek tool_choice grammar: {exc}') from exc
        return grammar

    def bind_generation_config(self, gen_config):
        """Record generation config flags needed during recipe response
        parsing."""
        self._skip_special_tokens = gen_config.skip_special_tokens

    @property
    def supports_glm_content_stop(self):
        # Non-streaming content stops collect stream deltas instead of parse_complete.
        """Return whether GLM-style content stop handling is compatible with
        this parser."""
        return (type(self).stream_chunk is DeepSeekRecipeResponseParser.stream_chunk
                and (self.request.stream or type(self).parse_complete is DeepSeekRecipeResponseParser.parse_complete))

    def _tail_tokens(self, ids, end):
        # At most three bytes of a UTF-8 character can still be incomplete.
        """Decode the trailing control tokens around a stop boundary."""
        return [self._backend.id_to_token(tid) or '' for tid in ids[max(0, end - 3):end]]

    def preview_stop_text(self, ids: list[int]) -> str | None:
        """Allow batching only when the preview stays in one channel."""
        if self._pending_ids or self._in_tool or self._pending_separator or not self._control_ids.isdisjoint(ids):
            return None
        if _incomplete_utf8_chars(self._tail_tokens(ids, len(ids))):
            return None
        if self._counting and self.separate_reasoning and not self._literal_output:
            return ''
        return self._backend.decode(ids, skip_special_tokens=self._literal_output and self._skip_special_tokens)

    def _utf8_parts(self, ids, final):
        """Yield intact ID runs and any visible text at the UTF-8 boundary."""
        if self._pending_ids:
            ids = self._pending_ids + ids
            self._pending_ids = []
        end = len(ids)
        if not end:
            return
        tokens = self._tail_tokens(ids, end)
        incomplete = _incomplete_utf8_chars(tokens)
        if incomplete and not final:
            # A BPE piece can contain a stop's last character and the start
            # of another. Retain only the unconsumed bytes, in ByteLevel's
            # one-symbol-per-byte alphabet, and emit the rest immediately.
            suffix = ''.join(tokens)[-3:]
            for size in range(1, len(suffix) + 1):
                if _incomplete_utf8_chars([suffix[-size:]]):
                    self._pending_ids = [self._backend.token_to_id(c) for c in suffix[-size:]]
                    break

        # StreamProcessor buffers even a *complete* U+FFFD at the end of
        # a token batch. Send just this exceptional tail as text. The three
        # UTF-8 bytes EF BF BD map directly to their ByteLevel symbols.
        partial = incomplete
        while end and (partial or ''.join(tokens)[-3:] == '\xef\xbf\xbd'):
            end -= 1
            tokens = self._tail_tokens(ids, end)
            partial = _incomplete_utf8_chars(tokens)
        if end:
            yield ids if end == len(ids) else ids[:end]
        if end < len(ids):
            tail = self._backend.decode(ids[end:], skip_special_tokens=False)
            yield tail[:len(tail) - incomplete]

    def _tool_delta(self, call):
        """Convert a recipe tool-call delta dictionary into a DeltaToolCall."""
        index = call['index']
        func = call['function']
        name = func.get('name')
        if name is not None and name in self._callable_names:
            self._call_indices[index] = len(self._call_indices)
        if index not in self._call_indices:
            return None
        return DeltaToolCall(index=self._call_indices[index], id=f'call_{shortuuid.random()}' if name else None,
                             type='function' if name else None, function=func)

    def _deltas(self, chunks):
        """Convert recipe streaming chunk objects into OpenAI chat delta
        objects."""
        for chunk in chunks:
            data = json.loads(chunk.to_json())
            delta = data['choices'][0]['delta']
            reasoning = delta.get('reasoning_content') or ''
            content = delta.get('content') or ''
            if not self.separate_reasoning:
                content, reasoning = reasoning + content, ''
            calls = [piece for call in delta.get('tool_calls') or () if (piece := self._tool_delta(call))]
            if reasoning or content or calls:
                yield DeltaMessage(role='assistant', content=content or None, reasoning_content=reasoning or None,
                                   tool_calls=calls or None), bool(calls)

    def stream_chunk(self, delta_text, delta_token_ids, *, final=False, engine_final=False,
                     finish_reason=None, **kwargs):
        """Parse a streaming token chunk through the official DeepSeek recipe
        parser."""
        if self._finished:
            return []
        ids = list(delta_token_ids or ())
        self._finished = final or engine_final
        # Count sampled IDs, including partial bytes, before any decoding.
        if self._counting:
            count = len(ids)
            if self._end_think in ids:
                count = ids.index(self._end_think)
                self._counting = False
            if self.reasoning_tokens is not None:
                self.reasoning_tokens += count
        parts = self._utf8_parts(ids, self._finished)
        if self._literal_output:
            content = ''.join(part if isinstance(part, str) else self._backend.decode(
                part, skip_special_tokens=self._skip_special_tokens) for part in parts)
            return [(DeltaMessage(role='assistant', content=content), False)] if content else []

        # A DSML block can buffer syntax before it reports a function name.
        # From its first control ID use conservative single-token stop checks.
        if self.parse_tool_calls_enabled and ids:
            self._in_tool |= self._dsml in ids
            # Recipe defers newlines and '<' until it can rule out a tool opener.
            self._pending_separator = self._backend.decode(ids[-1:], skip_special_tokens=False).endswith(('\n', '<'))
        chunks = []
        for part in parts:
            if part and not self._processor.finished:
                chunk = (recipe.InferenceChunk.text(part) if isinstance(part, str)
                         else recipe.InferenceChunk.tokens(part))
                chunks.extend(self._processor.push(chunk))
        if self._finished and not self._processor.finished:
            if finish_reason == 'abort':
                self._processor.close()
            else:
                reason = (recipe.InferenceFinishReason.Length if finish_reason == 'length'
                          else recipe.InferenceFinishReason.Stop)
                chunks.extend(self._processor.push(recipe.InferenceChunk.finish(reason)))
        return list(self._deltas(chunks))

    def parse_complete(self, text, token_ids=None, *, output_chunks=None, **kwargs):
        """Prefer engine chunks and IDs to preserve literal BPE spellings.

        With text alone, the checkpoint tokenizer interprets special-token spellings as controls because the original
        token boundaries are lost.
        """
        if output_chunks is None:
            if not token_ids and text:
                token_ids = self._backend.encode(text, add_special_tokens=False).ids
            output_chunks = [(text, token_ids or [], True)]
        content, reasoning, deltas = [], [], []
        # A caller may supply only non-terminal batches. A second finish is a no-op.
        for chunk_text, ids, engine_final in chain(output_chunks, [('', [], True)]):
            for delta, _ in self.stream_chunk(chunk_text, ids, engine_final=engine_final, **kwargs):
                if delta.content:
                    content.append(delta.content)
                if delta.reasoning_content:
                    reasoning.append(delta.reasoning_content)
                if delta.tool_calls:
                    deltas.extend(delta.tool_calls)
        calls = ToolParser.build_tool_calls(deltas)
        return ''.join(content) or None, calls or None, ''.join(reasoning) or None
