# Copyright (c) OpenMMLab. All rights reserved.

from .json_tool_parser import JsonToolParser
from .tool_parser import ToolParserManager


@ToolParserManager.register_module('llama3')
class Llama3JsonToolParser(JsonToolParser):
    """Tool parser for Llama3 JSON tool-call payloads."""

    argument_field = 'parameters'
    allows_untagged_tool_call = True

    @classmethod
    def get_tool_open_tag(cls) -> str | None:
        return '<|python_tag|>'

    @classmethod
    def get_tool_close_tag(cls) -> str | None:
        return None

    @classmethod
    def match_untagged_tool_call(cls, text: str) -> bool | None:
        """Llama 3.1+ chat templates render custom tool calls as bare
        ``{"name": ..., "parameters": ...}`` JSON without
        ``<|python_tag|>``."""
        compact = ''.join(text.split())
        prefix = '{"name"'
        if len(compact) < len(prefix):
            return None if prefix.startswith(compact) else False
        return compact.startswith(prefix)
