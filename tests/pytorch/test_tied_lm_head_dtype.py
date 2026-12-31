from types import SimpleNamespace

import torch
from torch import nn

from lmdeploy.pytorch.models.utils.model import DeployModelMixinV1


class ToyTiedModel(nn.Module, DeployModelMixinV1):

    def __init__(self, head_dtype):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=True)
        self.embedding = nn.Embedding(16, 8, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(8, 16, bias=False, dtype=head_dtype)

    def get_input_embeddings(self):
        return self.embedding


def test_tied_bf16_embedding_preserves_fp32_head():
    model = ToyTiedModel(torch.float32)
    model.update_weights()
    assert model.lm_head.weight.dtype == torch.float32
    torch.testing.assert_close(model.lm_head.weight, model.embedding.weight.float(), rtol=0, atol=0)
    hidden = model.embedding(torch.arange(3))
    assert model.get_logits(hidden).dtype == torch.float32


def test_tied_embeddings_still_share_identical_dtypes():
    model = ToyTiedModel(torch.bfloat16)
    model.update_weights()
    assert model.lm_head.weight is model.embedding.weight
