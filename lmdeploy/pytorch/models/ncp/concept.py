# Copyright (c) OpenMMLab. All rights reserved.
"""Raw-logit prediction heads and codebook composition."""
import torch
from torch.nn import functional as F


def predict_concept(hidden, heads, codebooks, row_layout):
    """Use raw head logits; MUDD route softmax is unrelated to codebooks."""
    if not len(hidden):
        return hidden
    rows = 64 if row_layout.fc1_rows == 64 else 8192
    outputs = []
    for part in hidden.split(rows):
        padded = F.pad(part, (0, 0, 0, rows - len(part)))
        logits = F.linear(padded, heads.weight, heads.bias)[:len(part)]
        outputs.append(logits.clone() if len(part) < rows else logits)
    logits = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
    logits = logits.reshape(1, len(hidden), codebooks.shape[0], codebooks.shape[1])
    return torch.einsum('bshn,hnd->bshd', logits, codebooks).flatten(-2).squeeze(0)
