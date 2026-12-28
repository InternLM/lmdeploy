# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Engine-level golden gate for the W4A16 GEMM routes.

One public AWQ checkpoint, two engine runs over the same fixed prompt set:
the AWQ Triton route is the reference, the TurboMind route the candidate.
Gates: top-1 agreement, greedy agreement, truncated KL on the top-20
first-token logits.
"""

import os

import pytest
import torch

from tests.pytorch.tm_4bit_utils import skip_on_hopper

HF_AWQ_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct-AWQ'
GOLDEN_ENV = 'LMDEPLOY_RUN_W4A16_GOLDEN'

pytestmark = [
    skip_on_hopper,
    pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA'),
    pytest.mark.skipif(os.getenv(GOLDEN_ENV) != '1',
                       reason=f'set {GOLDEN_ENV}=1 to download the golden model'),
]


def _model_dir():
    """Resolve the golden checkpoint through the configured model hub."""
    from lmdeploy.utils import get_model

    return get_model(HF_AWQ_MODEL)


class TestGoldenGate:
    """The TurboMind route tracks the AWQ Triton route on real weights."""

    def test_tm_route_matches_triton_reference(self, tmp_path):
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from w4a16_golden import PROMPTS, dump_reference, gate_against, run_engine

        model_dir = _model_dir()
        reference = dump_reference(model_dir, str(tmp_path / 'awq_ref.json'))
        results = run_engine(model_dir, PROMPTS, backend='turbomind')
        gate = gate_against(reference, results)
        assert gate['top1_agreement'] >= 0.97, gate
        # Greedy compares whole 16-token continuations, so one tie flip at the
        # flat logits of a 0.5B model cascades into a mismatched sequence;
        # top1 agreement and the KL gate are the numeric anchors here.
        assert gate['greedy_agreement'] >= 0.90, gate
        assert gate['worst_truncated_kl'] <= gate['kl_threshold'], gate
