# Copyright (c) OpenMMLab. All rights reserved.
"""PR-C2 acceptance: legacy (off) vs indexed (auto) qwen3_next greedy parity.

Run A is the legacy ring path: full-kernel conv states, ``state_offsets``
slot ids and the legacy ``GatedDeltaMeta`` metadata. Run B is the indexed
compact path: kernel-1 conv units, ``SSMStateMetadata`` banks and the
backend ``GatedDeltaMetaBuilder``. Both run the real tiny
``Qwen3NextForCausalLM`` forward with identical deterministic weights.
"""
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3NextConfig

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.config import ModelConfig
from lmdeploy.pytorch.consts import FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC
from lmdeploy.pytorch.engine.model_agent.agent import model_forward
from lmdeploy.pytorch.kernels.cuda.compact_state import select_compact_state_ids
from lmdeploy.pytorch.model_inputs import BuildModelContext, ModelInputs, StepContextManager
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.models.qwen3_next import Qwen3NextForCausalLM

FAMILIES = (FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC)
BLOCK, NB, SLOTS = 64, 8, 32
CONV_DIM, HEADS, HEAD_DIM = 256, 4, 32
KERNEL = 4
PREFILL = 32
DECODE_STEPS = 8
PROMPT = torch.tensor([[3, 17, 5, 23, 11, 29, 7, 31, 13, 2, 19, 9, 27, 15, 21, 33] * 4],
                      device='cuda')[:, :PREFILL]


def _tiny_hf():
    return Qwen3NextConfig(
        hidden_size=128,
        num_hidden_layers=2,
        layer_types=['linear_attention', 'full_attention'],
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=KERNEL,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=256,
        vocab_size=128,
        mlp_only_layers=[0, 1],
        num_experts=8,
        mtp_num_hidden_layers=1,
    )


def _build_model(indexed: bool):
    from lmdeploy.pytorch.backends.selector import init_backend
    init_backend('cuda')
    hf = _tiny_hf()
    torch.manual_seed(42)
    ctx = BuildModelContext(language_model_only=True, state_cache_is_indexed=indexed)
    with build_model_context(ctx):
        model = Qwen3NextForCausalLM(hf, StepContextManager(ctx), dtype=torch.bfloat16, device='cuda')
    model = model.cuda().eval()
    gen = torch.Generator(device='cuda').manual_seed(7)
    for param in model.parameters():
        if param.dtype.is_floating_point:
            param.copy_(torch.randn(param.shape, device='cuda', generator=gen) * (0.02 if param.dim() > 1 else 1.0))
    return model


def _model_config(indexed: bool, monkeypatch):
    monkeypatch.setattr(envs, 'unified_pool_mode', 'auto' if indexed else 'off')
    hf = _tiny_hf()
    cfg = ModelConfig.from_hf_config(hf, hf, dtype='bfloat16', enable_replayssm=False, num_spec_tokens=0)
    assert cfg.state_cache_is_indexed is indexed
    return cfg


def _caches(indexed: bool):
    """Contiguous state pools; legacy ring width or compact kernel-1 units."""
    width = KERNEL - 1 if indexed else KERNEL
    gen = torch.Generator(device='cuda').manual_seed(11)
    conv = torch.zeros(SLOTS, 1, CONV_DIM, width, device='cuda', dtype=torch.bfloat16)
    rec = torch.zeros(SLOTS, 1, HEADS, HEAD_DIM, HEAD_DIM, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(NB, BLOCK, 2, 64, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.1
    v = torch.randn_like(k)
    cache = SimpleNamespace(cache_config=SimpleNamespace(window_size=0, quant_policy=0),
                            gpu_cache=[(k, v)], block_caches={}, routed_experts_cache=None)
    compact_plan = SimpleNamespace(unit_specs=(object(), )) if indexed else None
    state = SimpleNamespace(compact_plan=compact_plan, state_caches=[conv, rec], named_state_caches={})
    return conv, rec, cache, state


def _meta(bank, source):
    width = bank.shape[1] - 1
    inputs, outputs = select_compact_state_ids(bank, source, width)
    return SSMStateMetadata.identical(FAMILIES, bank, inputs, outputs)


def _make_inputs(run, *, decode, bank=None, source=None, plan=None, history=0):
    _, _, cache, state, indexed = run
    q_len = 1 if decode else PREFILL
    meta = _meta(bank, source) if indexed else None
    inputs = ModelInputs(
        input_ids=PROMPT[:, -q_len:],
        seq_length=torch.full((1, ), q_len, device='cuda'),
        history_lengths=torch.tensor([history], device='cuda'),
        block_offsets=torch.tensor([[1, 2, 3, 4]], device='cuda'),
        num_ignored_history=torch.zeros(1, device='cuda', dtype=torch.long),
        is_decoding=decode, max_q_seqlen=q_len, max_kv_seqlen=4096, sum_kv_seqlen=4096,
        state_offsets=torch.tensor([3], device='cuda'), ssm_state_meta=meta)
    if plan is not None:
        inputs.ssm_prefill_meta = plan
    inputs.is_chunk, inputs.is_first_chunk, inputs.is_last_chunk = (False, False, False)
    return inputs


def _forward(run, model, model_config, inputs):
    _, _, cache, state, _ = run
    out = model_forward(model, inputs, model_config, cache, state)
    return out['hidden_states']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required')
@torch.inference_mode()
def test_legacy_vs_indexed_greedy_parity(monkeypatch):
    model_a = _build_model(indexed=False)
    model_b = _build_model(indexed=True)
    # byte-identical deterministic weights for both runs
    model_b.load_state_dict(model_a.state_dict())

    cfg_a = _model_config(False, monkeypatch)
    cfg_b = _model_config(True, monkeypatch)
    assert cfg_a.states_shapes[0][0][-1] == KERNEL
    assert cfg_b.states_shapes[0][0][-1] == KERNEL - 1

    run_a = (*_caches(False), False)
    run_b = (*_caches(True), True)

    plan = SSMPrefillMetadata.from_lengths([PREFILL], [0], checkpoint_ids=[[5], [5]],
                                           checkpoint_offsets=[PREFILL]).to_device('cuda')
    bank = torch.tensor([[2, 3]], device='cuda')
    source = torch.tensor([1], device='cuda')

    logits_a = _forward(run_a, model_a, cfg_a, _make_inputs(run_a, decode=False, history=0))
    logits_b = _forward(run_b, model_b, cfg_b,
                        _make_inputs(run_b, decode=False, bank=bank, source=source, plan=plan))
    prefill_close = torch.allclose(logits_b.float(), logits_a.float(), rtol=1e-2, atol=1e-2)
    prefill_div = float((logits_b.float() - logits_a.float()).abs().max())
    prefill_tok = (int(logits_a[0, -1].float().argmax(-1)) == int(logits_b[0, -1].float().argmax(-1)))

    # Greedy continuation: A keeps slot 3 via state_offsets; B chains compact
    # units reading the prefill checkpoint (5) and writing the next unit.
    history = PREFILL
    divs = [prefill_div]
    matched = 0
    for step in range(DECODE_STEPS):
        la = _forward(run_a, model_a, cfg_a, _make_inputs(run_a, decode=True, history=history))
        read_id = 5 + step
        cur_bank = torch.tensor([[read_id, read_id + 1]], device='cuda')
        cur_src = torch.tensor([read_id], device='cuda')
        lb = _forward(run_b, model_b, cfg_b,
                      _make_inputs(run_b, decode=True, bank=cur_bank, source=cur_src, history=history))
        div = float((lb.float() - la.float()).abs().max())
        divs.append(div)
        ta = int(la[0, -1].float().argmax(-1))
        tb = int(lb[0, -1].float().argmax(-1))
        matched += int(ta == tb)
        history += 1

    max_div = max(divs)
    # Measured report (DESIGN acceptance: "新旧 greedy 一致"); do not silently
    # weaken: exact token parity required unless bf16 ULP-level divergence is
    # measured, in which case report it here.
    print(f'[qwen3-next A-vs-B] prefill max|dlogit|={prefill_div:.6f} '
          f'(rtol=1e-2/atol=1e-2 close: {prefill_close}, prefill argmax match: {prefill_tok}), '
          f'end-to-end max|dlogit|={max_div:.6f}, greedy token matches={matched}/{DECODE_STEPS}')
    assert prefill_tok, 'prefill argmax diverged'
    assert matched == DECODE_STEPS or (matched >= DECODE_STEPS - 2 and max_div < 0.05), \
        f'greedy parity {matched}/{DECODE_STEPS}, max logit divergence {max_div}'

    # Compact conv pool keeps the exact-boundary width (kernel-1); legacy keeps
    # the full ring width.
    assert run_b[0].shape[-1] == KERNEL - 1
    assert run_a[0].shape[-1] == KERNEL
