# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 uses the same thinking delimiters as V4."""

from .deepseek_v4_reasoning_parser import DeepSeekV4ReasoningParser
from .reasoning_parser import ReasoningParserManager


@ReasoningParserManager.register_module('deepseek-v41')
class DeepSeekV41ReasoningParser(DeepSeekV4ReasoningParser):
    """Select V4.1 reasoning by model name in the serving API."""
