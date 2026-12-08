"""Small synthetic phase-rounding fixture; no checkpoint or model weights.

The per-slot bias is folded into the FP32 score operands; the supplied APE is zero. Repeating this row makes mixed phase
selection observable and deterministic.
"""
import base64
import zlib

import torch

_DATA = (
    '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'
)


def kpool_recompute_case():
    raw = zlib.decompress(base64.b64decode(_DATA))
    assert len(raw) == 3072
    keys = torch.frombuffer(bytearray(raw[:1024]), dtype=torch.bfloat16).reshape(1, 4, 128)
    scores = torch.frombuffer(bytearray(raw[1024:]), dtype=torch.float32).reshape(1, 4, 128)
    return dict(keys=keys.repeat(16, 1, 1), scores=scores.repeat(16, 1, 1),
                ape=torch.zeros(4, 128, dtype=torch.float32))
