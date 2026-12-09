# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1's DSML tags include a space before their tag names."""

from .deepseek_v32_tool_parser import DeepSeekV32ToolParser
from .tool_parser import ToolParserManager


@ToolParserManager.register_module('deepseek-v41')
class DeepSeekV41ToolParser(DeepSeekV32ToolParser):
    """Parse the official V4.1 ``<｜DSML｜ calls>`` stream."""

    # Enable mandatory tool grammar only after verifying a V4.1 XGrammar profile.
    structural_tag_model = None
    dsml_token = '｜DSML｜ '
    tool_calls_block_name = 'calls'
    tool_close_prefixes = (
        '</｜DSML｜ calls', '</｜DSML｜ call', '</｜DSML｜ ca', '</｜DSML｜ c',
        '</｜DSML｜ ', '</｜DSML｜', '</',
    )
    _invoke_prefixes = ('<｜DSML｜ inv', '<｜DSML｜ ', '<｜DSML｜', '<')
    _parameter_prefixes = ('<｜DSML｜ ', '<｜DSML｜', '<')
    _invoke_close_prefixes = ('</｜DSML｜ invoke', '</｜DSML｜ inv', '</｜DSML｜ ', '</｜DSML｜', '</')
    _parameter_close_prefixes = ('</｜DSML｜ parameter', '</｜DSML｜ ', '</｜DSML｜', '</')
