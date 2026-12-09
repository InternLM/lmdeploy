# Copyright (c) OpenMMLab. All rights reserved.
"""The 1017 encoder's syntax differs from the earlier DeepSeek-V4 syntax."""

import pytest

from lmdeploy.model import DeepseekV41ChatTemplate


def test_v41_user_prompt():
    template = DeepseekV41ChatTemplate()
    assert template.messages2prompt([{'role': 'user', 'content': 'hello'}]) == (
        '<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>')


def test_assistant_prefix_omits_eos():
    template = DeepseekV41ChatTemplate()
    messages = [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'partial'}]
    prompt = template.messages2prompt(messages, continue_final_message=True)
    assert prompt.endswith('<｜Assistant｜></think>partial')
    assert '<｜end▁of▁sentence｜>' not in prompt
    assert 'wo_eos' not in messages[-1]


def test_assistant_prefix_requires_assistant():
    with pytest.raises(ValueError, match='final assistant'):
        DeepseekV41ChatTemplate().messages2prompt([{'role': 'user', 'content': 'hello'}],
                                                  continue_final_message=True)
