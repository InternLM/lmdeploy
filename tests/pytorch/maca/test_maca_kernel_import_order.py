# Copyright (c) OpenMMLab. All rights reserved.
"""A same-named kernel submodule must never shadow a kernel callable."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize('preload', [False, True])
def test_kernel_callables_survive_module_import_order(preload):
    code = f'''
import importlib
kernel_exports = {{
    'rms_norm': ['rms_norm'],
    'rms_norm_gated': ['rms_norm_gated'],
    'activation': ['silu_and_mul'],
    'apply_rotary_pos_emb': ['apply_rotary_pos_emb'],
    'attention': ['flash_attention_fwd', 'paged_attention_fwd'],
    'fill_kv_cache': ['fill_kv_cache', 'flatten_kv_cache'],
    'copy_cache': ['copy_cache_blocks', 'decode_save_mask'],
    'causal_conv1d': ['causal_conv1d_fn', 'causal_conv1d_update'],
    'gated_delta_rule': ['chunk_gated_delta_rule', 'fused_sigmoid_gating_delta_rule_update'],
    'fused_moe': ['fused_moe'],
    'moe_gating_topk_softmax': ['moe_gating_topk_softmax'],
    'multinomial_sampling': ['multinomial_sampling'],
    'rejection_sampling': ['greedy_rejection_sample', 'random_rejection_sample', 'sample_recovered_tokens'],
}}
if {preload!r}:
    for submod in kernel_exports:
        importlib.import_module('lmdeploy.pytorch.kernels.maca.' + submod)
for submod, names in kernel_exports.items():
    mod = importlib.import_module('lmdeploy.pytorch.kernels.maca.' + submod)
    for name in names:
        assert callable(getattr(mod, name)), (submod, name, getattr(mod, name))
'''
    subprocess.run([sys.executable, '-c', code], check=True)
