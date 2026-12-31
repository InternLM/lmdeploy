# Copyright (c) OpenMMLab. All rights reserved.
from .reasoning_parser import ReasoningParser, ReasoningParserManager


@ReasoningParserManager.register_module('deepseek-v41')
class DeepSeekV41ReasoningParser(ReasoningParser):
    """Reasoning parser for DeepSeek-V4.1 thinking mode.

    Keeps ``token_id_terminals = ()`` (same as ``deepseek-v3``/``v32``/``v4``): the DeepSeek-V4.1 tokenizer defines
    ``normalizer = Sequence([])`` and ``normalized = True`` on ``<think>``/``</think>``, which
    :func:`lmdeploy.serve.parsers.token_id_scanner.build_token_profile` explicitly rejects.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.thinking_mode = kwargs.get('thinking_mode', None)
        self.thinking = kwargs.get('thinking', None)
        self.enable_thinking = kwargs.get('enable_thinking', None)

    def starts_in_reasoning_mode(self) -> bool:
        """Return whether generation starts inside a thinking block for the
        request."""
        if self.thinking_mode is not None:
            return self.thinking_mode == 'thinking'
        if self.thinking is not None:
            return bool(self.thinking)
        if self.enable_thinking is not None:
            return bool(self.enable_thinking)
        return False
