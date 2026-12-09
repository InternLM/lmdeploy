# Copyright (c) OpenMMLab. All rights reserved.
import json

from lmdeploy.serve.parsers.tool_parser.deepseek_v41_tool_parser import DeepSeekV41ToolParser


def test_v41_streaming_tool_tag_boundaries():
    parser = DeepSeekV41ToolParser()
    token = parser.dsml_token
    from tests.test_lmdeploy.serve.parsers.helpers import feed_tool_chunks, tool_arguments

    chunks = [
        f'<{token}invoke name="search">',
        f'<{token}parameter name="query" string="true">Deep',
        f'Seek</{token}parameter>',
        f'</{token}invoke>',
        '</｜DSML｜ ca', 'lls>',
    ]
    pending, deltas, _ = feed_tool_chunks(parser, chunks)
    assert pending == ''
    assert parser.block_closed
    assert [delta.function.name for delta in deltas if delta.function.name] == ['search']
    assert json.loads(tool_arguments(deltas)) == {'query': 'DeepSeek'}
