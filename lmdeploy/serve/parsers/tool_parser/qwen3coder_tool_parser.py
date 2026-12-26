# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from collections.abc import Mapping
from itertools import accumulate
from typing import Any, ClassVar, Literal

from .tool_parser import ToolParserManager
from .xml_tool_parser import XmlToolParser


@ToolParserManager.register_module(['qwen3coder'])
class Qwen3CoderToolParser(XmlToolParser):
    """Parse Qwen function and parameter tags with the XML state machine.

    ``<function=...>`` resolves ``function``; ``<parameter=...>`` and
    ``</function>`` are handled by ``arg_start``; the remainder of the
    parameter opener resolves ``arg_name``.

    Outer tool-call boundaries are identified by token ID, so ordinary tokens
    spelling the same tags remain literal text. Function and parameter tags
    retain the XML parsing rules.
    """

    token_id_terminals: ClassVar[tuple[str, ...]] = ('<tool_call>', '</tool_call>')
    structural_tag_model = 'qwen_3_coder'
    reasoning_structural_tag_model = 'qwen_3_5'
    strip_value_newlines = True

    func_prefix = '<function='
    func_suffix = '</function>'
    param_prefix = '<parameter='
    param_suffix = '</parameter>'
    arg_value_close_tag = param_suffix
    # Text-mode streams can split the tag at any character, regardless of Qwen's usual tokenization.
    arg_value_close_prefixes = tuple(accumulate(param_suffix[:-1]))[::-1]

    @classmethod
    def constrain_token_id_boundaries(cls, response_format: dict[str, Any],
                                      controls: Mapping[int, str]) -> dict[str, Any]:
        if not cls.token_id_terminals:
            return response_format
        from .qwen3coder_tool_constraints import constrain_token_id_boundaries

        return constrain_token_id_boundaries(response_format, controls)

    @classmethod
    def get_tool_open_tag(cls) -> str | None:
        return '<tool_call>'

    @classmethod
    def get_tool_close_tag(cls) -> str | None:
        return '</tool_call>'

    def _consume_function(
        self,
        payload: str,
        pos: int,
        final: bool,
    ) -> tuple[int, str, Literal['arg_start', 'done']] | None:
        """Consume a complete ``<function=name>`` opener from ``function``."""
        start = payload.find(self.func_prefix, pos)
        if start < 0:
            return None
        name_start = start + len(self.func_prefix)
        name_end = payload.find('>', name_start)
        if name_end < 0:
            return None

        return name_end + 1, payload[name_start:name_end].strip(), 'arg_start'

    def _consume_arg_start(self, payload: str, pos: int) -> tuple[int, Literal['arg_name', 'done']] | None:
        """Enter ``arg_name`` or finish at the inner function close tag."""
        param_start = payload.find(self.param_prefix, pos)
        func_end = payload.find(self.func_suffix, pos)
        if func_end >= 0 and (param_start < 0 or func_end < param_start):
            return func_end + len(self.func_suffix), 'done'
        if param_start < 0:
            return None

        return param_start + len(self.param_prefix), 'arg_name'

    def _consume_arg_name(self, payload: str, pos: int) -> tuple[int, str] | None:
        """Read the parameter name and return the raw-value start."""
        name_end = payload.find('>', pos)
        if name_end < 0:
            return None

        return name_end + 1, payload[pos:name_end].strip()

    def _stable_arg_value_end(self, payload: str, start: int) -> int:
        """Keep a possible closing tag buffered until it matches or diverges."""
        if payload.endswith(self.arg_value_close_prefixes, start):
            # Each prefix contains exactly one '<', at its start.
            return payload.rindex('<', start)
        return len(payload)
