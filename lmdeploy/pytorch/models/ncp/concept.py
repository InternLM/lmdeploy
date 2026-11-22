# Copyright (c) OpenMMLab. All rights reserved.
"""Raw-logit prediction heads and codebook composition."""
import torch


def predict_concept(hidden, heads, codebooks, project_heads):
    """Use raw head logits; MUDD route softmax is unrelated to codebooks."""
    if not len(hidden):
        return hidden
    logits = project_heads(hidden, heads.weight, heads.bias)
    logits = logits.reshape(1, len(hidden), codebooks.shape[0], codebooks.shape[1])
    return torch.einsum('bshn,hnd->bshd', logits, codebooks).flatten(-2).squeeze(0)
