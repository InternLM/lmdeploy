# Copyright (c) OpenMMLab. All rights reserved.
import pickle

from lmdeploy.serve.openai.chat_completions.logits_processors import logit_bias_logits_processor


class _Tokenizer:
    vocab_size = 4


def test_logit_bias_processor_is_picklable():
    """The PyTorch mp backend pickles logits processors to the engine
    process."""
    processor = logit_bias_logits_processor({'1': 4.0, '2': -200}, _Tokenizer())

    restored = pickle.loads(pickle.dumps(processor))

    assert restored([], [0.0, 1.0, 3.0, 0.0]) == [0.0, 5.0, -97.0, 0.0]
