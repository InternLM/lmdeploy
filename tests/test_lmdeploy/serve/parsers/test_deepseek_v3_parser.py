from lmdeploy.serve.openai.protocol import ChatCompletionRequest
from lmdeploy.serve.parsers import ResponseParserManager
from lmdeploy.serve.parsers.reasoning_parser import ReasoningParserManager

from .helpers import first_stream_delta

MODEL_ID = 'deepseek-ai/DeepSeek-V3.1'


def _make_parser(enable_thinking):
    cls = ResponseParserManager.get('default')
    cls.reasoning_parser_cls = ReasoningParserManager.get('deepseek-v3')
    cls.tool_parser_cls = None
    request = ChatCompletionRequest(
        model=MODEL_ID,
        messages=[],
        stream=True,
        chat_template_kwargs={'enable_thinking': enable_thinking},
    )
    return cls(request=request)


class TestDeepSeekV3ReasoningParser:

    def test_enable_thinking_none(self):
        parser = _make_parser(enable_thinking=None)
        delta_msg, tool_emitted = first_stream_delta(parser.stream_chunk(delta_text='hello', delta_token_ids=[]))
        assert tool_emitted is False
        assert delta_msg is not None
        assert delta_msg.content == 'hello'
        assert delta_msg.reasoning_content is None

    def test_enable_thinking_true(self):
        parser = _make_parser(enable_thinking=True)
        delta_msg, tool_emitted = first_stream_delta(parser.stream_chunk(delta_text='hello', delta_token_ids=[]))
        assert tool_emitted is False
        assert delta_msg is not None
        assert delta_msg.content is None
        assert delta_msg.reasoning_content == 'hello'


def test_reasoning_usage_looks_up_marker_ids_without_exporting_vocab():
    class Tokenizer:
        vocab = {'<think>': 0, '</think>': 7}
        exports = 0

        @property
        def backend_tokenizer(self):
            return self

        def token_to_id(self, token):
            return self.vocab.get(token)

        def get_vocab(self):
            self.exports += 1
            return self.vocab

    class Parser(ResponseParserManager.get('default')):
        pass

    tokenizer = Tokenizer()
    Parser.set_parsers('deepseek-v3', 'qwen3coder', tokenizer)
    setup_exports = tokenizer.exports
    request = ChatCompletionRequest(model=MODEL_ID, messages=[], stream=True)
    for _ in range(2):
        parser = Parser(request)
        parser._update_reasoning_tokens([3, 0, 4, 5, 7, 6])
        assert parser.reasoning_tokens == 2
    assert tokenizer.exports == setup_exports

    # Some wrappers expose extra tokens only through the public vocabulary.
    tokenizer.vocab = {'<think>': 1, '</think>': 8}
    tokenizer.token_to_id = lambda token: None
    parser = Parser(request)
    parser._update_reasoning_tokens([1, 4, 8, 6])
    assert parser.reasoning_tokens == 1
    assert tokenizer.exports == setup_exports + 1
