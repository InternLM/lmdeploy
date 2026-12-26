# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import json

from lmdeploy import deepseek_v41_encoding
from lmdeploy.serve.openai.protocol import DeltaToolCall

from .deepseek_v32_tool_parser import DeepSeekV32ToolParser
from .tool_parser import ToolParserManager


def _proper_prefixes(marker: str) -> tuple[str, ...]:
    """Return all non-empty proper prefixes of ``marker``, longest first."""
    return tuple(marker[:i] for i in range(len(marker) - 1, 0, -1))


@ToolParserManager.register_module('deepseek-v41')
class DeepSeekV41ToolParser(DeepSeekV32ToolParser):
    """Tool parser for DeepSeek-V4.1 spaced DSML tool-call blocks.

    Uses ``<｜DSML｜ calls>``, ``<｜DSML｜ invoke>``, and ``<｜DSML｜ parameter>`` (leading-space tag names) and holds
    back every proper character prefix of each structural marker so streaming behaves identically to one-shot parsing
    across arbitrary token, character, or decoded UTF-8 byte splits.
    """

    structural_tag_model = 'deepseek_v4_1'

    dsml_token = deepseek_v41_encoding.dsml_token
    tool_calls_block_name = deepseek_v41_encoding.tool_calls_block_name
    tool_call_tag_name = deepseek_v41_encoding.tool_call_tag_name
    tool_parameter_tag_name = deepseek_v41_encoding.tool_parameter_tag_name

    # All non-empty proper prefixes (longest first) cover every character and token boundary.
    tool_close_prefixes = _proper_prefixes(f'</{dsml_token}{tool_calls_block_name}>')
    _invoke_prefixes = _proper_prefixes(f'<{dsml_token}{tool_call_tag_name}')
    _parameter_prefixes = _proper_prefixes(f'<{dsml_token}{tool_parameter_tag_name}')
    _invoke_close_prefixes = _proper_prefixes(f'</{dsml_token}{tool_call_tag_name}>')
    _parameter_close_prefixes = _proper_prefixes(f'</{dsml_token}{tool_parameter_tag_name}>')

    def _consume_stream_payload(self, text: str, deltas: list[DeltaToolCall], *, final: bool) -> int:
        """Consume the stable prefix of a V4.1 spaced-DSML payload and append tool deltas."""
        pos = 0
        invoke_tag = f'<{self.dsml_token}{self.tool_call_tag_name}'
        parameter_tag = f'<{self.dsml_token}{self.tool_parameter_tag_name}'
        invoke_close_tag = f'</{self.dsml_token}{self.tool_call_tag_name}>'
        parameter_close_tag = f'</{self.dsml_token}{self.tool_parameter_tag_name}>'
        section_close_tag = self.get_tool_close_tag()
        assert section_close_tag is not None
        size = len(text)

        while pos < size:
            if self._phase == 'invoke_start':
                while pos < size and text[pos].isspace():
                    pos += 1
                if pos == size:
                    break
                if text.startswith(section_close_tag, pos):
                    self._payload_closed = True
                    break
                if text.startswith(invoke_tag, pos):
                    pos += len(invoke_tag)
                    self._phase = 'invoke_header'
                    continue
                next_pos = self._next_marker(
                    text,
                    pos,
                    (
                        (invoke_tag, self._invoke_prefixes),
                        (section_close_tag, self.tool_close_prefixes),
                    ),
                )
                if next_pos == pos:
                    break
                pos = next_pos
                continue

            if self._phase == 'invoke_header':
                header_end = text.find('>', pos)
                if header_end < 0:
                    break
                name = self._attribute_value(text[pos:header_end], 'name')
                self._begin_call()
                self._emit_delta(deltas, name=name)
                self._emitted_param_count = 0
                pos = header_end + 1
                self._phase = 'parameter_or_invoke_end'
                continue

            if self._phase == 'parameter_or_invoke_end':
                while pos < size and text[pos].isspace():
                    pos += 1
                if pos == size:
                    break
                if text.startswith(invoke_close_tag, pos):
                    self._emit_arguments(deltas, '}' if self._emitted_param_count else '{}')
                    pos += len(invoke_close_tag)
                    self._phase = 'invoke_start'
                    continue
                if text.startswith(parameter_tag, pos):
                    pos += len(parameter_tag)
                    self._phase = 'parameter_header'
                    continue
                next_pos = self._next_marker(
                    text,
                    pos,
                    (
                        (parameter_tag, self._parameter_prefixes),
                        (invoke_close_tag, self._invoke_close_prefixes),
                    ),
                )
                if next_pos == pos:
                    break
                pos = next_pos
                continue

            if self._phase == 'parameter_header':
                header_end = text.find('>', pos)
                if header_end < 0:
                    break
                header = text[pos:header_end]
                param_name = self._attribute_value(header, 'name')
                is_string = self._attribute_value(header, 'string') == 'true'
                prefix = '{' if self._emitted_param_count == 0 else ', '
                quote = '"' if is_string else ''
                self._emit_arguments(
                    deltas,
                    f'{prefix}{json.dumps(param_name, ensure_ascii=False)}: {quote}',
                )
                self._emitted_param_count += 1
                self._value_scanner.reset()
                pos = header_end + 1
                self._phase = 'string_value' if is_string else 'json_value'
                continue

            if self._phase == 'string_value':
                value_end = text.find(parameter_close_tag, pos)
                if value_end >= 0:
                    self._emit_arguments(deltas, self._escape_string(text[pos:value_end]) + '"')
                    pos = value_end + len(parameter_close_tag)
                    self._phase = 'parameter_or_invoke_end'
                    continue
                stable_end = size if final else self._stable_prefix_end(text, self._parameter_close_prefixes, pos)
                if stable_end == pos:
                    break
                self._emit_arguments(deltas, self._escape_string(text[pos:stable_end]))
                pos = stable_end
                break

            if self._phase == 'json_value':
                if self._value_scanner.in_string and text.find('"', pos) < 0:
                    start = pos
                    pos = self._value_scanner.feed(text, pos)
                    if pos > start:
                        self._emit_arguments(deltas, text[start:pos])
                    break

                marker_at = text.find(parameter_close_tag, pos)
                if marker_at >= 0:
                    scan_limit = marker_at
                elif final:
                    scan_limit = size
                else:
                    scan_limit = self._stable_prefix_end(text, self._parameter_close_prefixes, pos)
                start = pos
                pos = self._value_scanner.feed(text, pos, scan_limit)
                if pos > start:
                    self._emit_arguments(deltas, text[start:pos])
                if self._value_scanner.complete:
                    self._phase = 'parameter_end'
                    continue
                if marker_at >= 0 and not self._value_scanner.in_string:
                    # The DSML boundary also terminates root scalars and malformed JSON values.
                    self._phase = 'parameter_end'
                    continue
                if scan_limit < size and self._value_scanner.in_string:
                    start = pos
                    pos = self._value_scanner.feed(text, pos)
                    if pos > start:
                        self._emit_arguments(deltas, text[start:pos])
                    if self._value_scanner.complete:
                        self._phase = 'parameter_end'
                        continue
                break

            if self._phase == 'parameter_end':
                while pos < size and text[pos].isspace():
                    pos += 1
                if pos == size:
                    break
                if not text.startswith(parameter_close_tag, pos):
                    next_pos = self._next_marker(
                        text,
                        pos,
                        ((parameter_close_tag, self._parameter_close_prefixes), ),
                    )
                    if next_pos == pos:
                        break
                    pos = next_pos
                    continue
                pos += len(parameter_close_tag)
                self._phase = 'parameter_or_invoke_end'
                continue

        return pos
