# Copyright (c) OpenMMLab. All rights reserved.
"""DefaultOpsBackend vs CudaOpsBackend BuildSpec parity and sleep/wakeup
survival tests for Qwen4."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import PretrainedConfig

from lmdeploy.pytorch.backends.cuda.op_backend import CudaOpsBackend
from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend
from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaMetaBuildSpec, GatedDeltaRuleBuildSpec
from lmdeploy.pytorch.backends.gated_residual import GatedResidualBuildSpec
from lmdeploy.pytorch.backends.moe import (
    FusedMoEBlockedF8BuildSpec,
    FusedMoEBuildSpec,
    SharedMoECombineBuildSpec,
    SoftmaxTopKBuildSpec,
)
from lmdeploy.pytorch.backends.norm import RMSNormBuildSpec, RMSNormGatedBuildSpec
from lmdeploy.pytorch.backends.ple import PLE_TOKEN_STATE
from lmdeploy.pytorch.backends.qsa import QSA_CACHE_NAMES, Qwen4AttentionMetadata
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.config import CacheConfig, QuantizationConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.layout import ContiguousStateCacheLayout
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.cache_engine.schema import build_state_cache_tensor_specs
from lmdeploy.pytorch.engine.cache_engine.view import NamedCacheView
from lmdeploy.pytorch.model_inputs import BuildModelContext, StepContext, StepContextManager, step_ctx_manager
from lmdeploy.pytorch.models.patch import build_model_context, build_patched_model
from lmdeploy.pytorch.models.qwen4_attention import Qwen4Attention
from lmdeploy.pytorch.models.qwen4_ple import Qwen4PLE
from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

_IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
pytestmark = pytest.mark.skipif(not _IS_SM90, reason='Requires SM90 H200 GPU')


def _has_flashinfer_qsa() -> bool:
    try:
        import flashinfer
        from flashinfer import sparse
        from packaging.version import Version

        return Version(flashinfer.__version__) >= Version('0.7.6') and hasattr(sparse, 'qsa_sparse_paged_attention')
    except Exception:
        return False


_FLASHINFER_QSA_SKIP = pytest.mark.skipif(
    not (_IS_SM90 and _has_flashinfer_qsa()),
    reason='Requires SM90 GPU and FlashInfer >= 0.7.6 qsa_sparse_paged_attention',
)


@pytest.mark.parametrize('variant, hidden_size, num_groups, unfolded_offset, shape', [
    ('gemma_tiled', 2048, 4, True, (1, 8, 8192)),
    ('gemma_untiled', 2048, 4, True, (1, 8, 8192)),
    ('ple_grouped', 2048, 4, True, (8, 8192)),
    ('ple_conv', 2048, 4, True, (8, 8192)),
    ('qsa_main', 256, 1, False, (8, 16, 256)),
])
@torch.inference_mode()
def test_rmsnorm_buildspec_parity(variant, hidden_size, num_groups, unfolded_offset, shape):
    rng = torch.Generator(device='cuda').manual_seed(101)
    spec = RMSNormBuildSpec(
        hidden_size=hidden_size,
        eps=1e-6,
        num_groups=num_groups,
        variant=variant,
        unfolded_offset=unfolded_offset,
    )
    ref_op = DefaultOpsBackend.build_op(spec)
    cuda_op = CudaOpsBackend.build_op(spec)

    x = torch.randn(shape, device='cuda', dtype=torch.bfloat16, generator=rng)
    weight = torch.randn((num_groups * hidden_size,), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.25
    out_ref = ref_op.forward(x, weight)
    out_cuda = cuda_op.forward(x, weight)
    torch.testing.assert_close(out_cuda, out_ref, rtol=1.6e-2, atol=2e-2)


@pytest.mark.parametrize('strided', [False, True])
@torch.inference_mode()
def test_rmsnorm_gated_sigmoid_buildspec_parity(strided):
    rng = torch.Generator(device='cuda').manual_seed(102)
    spec = RMSNormGatedBuildSpec(hidden_size=128, eps=1e-6, activation='sigmoid')
    ref_op = DefaultOpsBackend.build_op(spec)
    cuda_op = CudaOpsBackend.build_op(spec)

    tokens, heads, head_dim = 17, 32, 128
    x = torch.randn((tokens * heads, head_dim), device='cuda', dtype=torch.bfloat16, generator=rng)
    weight = torch.randn((head_dim,), device='cuda', dtype=torch.bfloat16, generator=rng)
    if strided:
        # Match Qwen4 GDN packed [tokens, 2, heads, 128][:, 1] layout (head stride == 128, token stride != heads*128).
        packed = torch.randn((tokens, 2, heads, head_dim), device='cuda', dtype=torch.bfloat16, generator=rng)
        z = packed[:, 1]
        assert not z.is_contiguous() and z.stride(1) == head_dim
        from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import try_sigmoid_rms_norm_strided_z

        assert try_sigmoid_rms_norm_strided_z(x, weight, z, 1e-6) is not None
    else:
        z = torch.randn((tokens * heads, head_dim), device='cuda', dtype=torch.bfloat16, generator=rng)

    out_ref = ref_op.forward(x, weight, z)
    out_cuda = cuda_op.forward(x, weight, z)
    torch.testing.assert_close(out_cuda, out_ref, rtol=1.6e-2, atol=1.6e-2)


@torch.inference_mode()
def test_softmax_topk_buildspec_parity_and_ties():
    rng = torch.Generator(device='cuda').manual_seed(103)
    spec = SoftmaxTopKBuildSpec(top_k=8, dim=-1, renormalize=True, deterministic_tie_break=True)
    ref_op = DefaultOpsBackend.build_op(spec)
    cuda_op = CudaOpsBackend.build_op(spec)

    logits = torch.randn((16, 256), device='cuda', dtype=torch.bfloat16, generator=rng)
    # Inject exact ties across experts so lowest expert ID must win.
    logits[0, :] = 0.0
    logits[0, [5, 19, 42, 77, 100, 120, 150, 200, 250]] = 3.0
    logits[1, :] = -2.0
    logits[1, 10:25] = 1.5

    ref_scores, ref_w, ref_ids = ref_op.forward_logits(logits)
    cuda_scores, cuda_w, cuda_ids = cuda_op.forward_logits(logits)
    torch.testing.assert_close(cuda_scores, ref_scores, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(cuda_w, ref_w, rtol=1e-4, atol=1e-4)
    assert torch.equal(cuda_ids.long(), ref_ids.long())
    assert cuda_ids[0].tolist() == [5, 19, 42, 77, 100, 120, 150, 200]
    assert cuda_ids[1].tolist() == list(range(10, 18))

    # Also verify route_scores parity on pre-softmaxed FP32 scores.
    ref_rw, ref_rids = ref_op.route_scores(ref_scores)
    cuda_rw, cuda_rids = cuda_op.route_scores(ref_scores)
    torch.testing.assert_close(cuda_rw, ref_rw, rtol=1e-4, atol=1e-4)
    assert torch.equal(cuda_rids.long(), ref_rids.long())


@torch.inference_mode()
def test_fused_moe_bf16_interleaved_and_fp8_ue8m0_and_shared_combine_parity(monkeypatch):
    rng = torch.Generator(device='cuda').manual_seed(104)
    # Use real Qwen4-35B-A3B geometry so Qwen4Bf16MoEImpl and UE8M0 FP8 paths are actually exercised.
    num_experts, top_k, hidden_dim, ffn_dim = 256, 8, 2048, 512
    tokens = 6

    x = torch.randn((tokens, hidden_dim), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.1
    logits = torch.randn((tokens, num_experts), device='cuda', dtype=torch.float32, generator=rng)
    probs = torch.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, top_k, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    # 1. BF16 FusedMoE with interleaved_up_gate_32 layout (exercises Qwen4Bf16MoEImpl when FlashInfer MoE is installed).
    from lmdeploy.pytorch.backends.cuda.moe import qwen4_bf16

    bf16_spec = FusedMoEBuildSpec(
        top_k=top_k,
        num_experts=num_experts,
        renormalize=False,
        hidden_dim=hidden_dim,
        ep_size=1,
        ep_group=None,
        layer_idx=0,
        output_dtype=torch.bfloat16,
        num_max_dispatch_tokens_per_rank=tokens,
        ffn_dim=ffn_dim,
        gate_up_layout='interleaved_up_gate_32',
    )
    ref_moe = DefaultOpsBackend.build_op(bf16_spec)
    cuda_moe = CudaOpsBackend.build_op(bf16_spec)
    w1_ckpt = (torch.randn((num_experts, 2 * ffn_dim, hidden_dim), device='cuda',
                           dtype=torch.bfloat16, generator=rng) * 0.02)
    w2_ckpt = torch.randn((num_experts, hidden_dim, ffn_dim), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02
    if qwen4_bf16.has_flashinfer_moe():
        assert type(cuda_moe).__name__ == 'Qwen4Bf16MoEImpl'
        w1_ref_param = torch.empty_like(w1_ckpt)
        w1_cuda_param = torch.empty_like(w1_ckpt)
        ref_moe.load_gate_up(w1_ref_param, w1_ckpt)
        cuda_moe.load_gate_up(w1_cuda_param, w1_ckpt)
        assert torch.equal(w1_ref_param, w1_cuda_param)
        w1_ref, w2_ref = ref_moe.update_weights(w1_ref_param, w2_ckpt.clone())
        w1_cuda, w2_cuda = cuda_moe.update_weights(w1_cuda_param, w2_ckpt.clone())
        out_ref = ref_moe.forward(x, topk_w, topk_ids, w1_ref, w2_ref)
        out_cuda = cuda_moe.forward(x, topk_w, topk_ids, w1_cuda, w2_cuda)
    else:
        assert type(cuda_moe).__name__ == 'TritonFusedMoEImpl'
        std_ref = DefaultOpsBackend.build_op(FusedMoEBuildSpec(
            top_k=top_k, num_experts=num_experts, renormalize=False, hidden_dim=hidden_dim,
            ep_size=1, ep_group=None, layer_idx=0, output_dtype=torch.bfloat16,
            num_max_dispatch_tokens_per_rank=tokens, ffn_dim=ffn_dim, gate_up_layout='gate_up'))
        out_ref = std_ref.forward(x, topk_w, topk_ids, w1_ckpt, w2_ckpt)
        out_cuda = cuda_moe.forward(x, topk_w, topk_ids, w1_ckpt, w2_ckpt)
    torch.testing.assert_close(out_cuda, out_ref, rtol=4e-2, atol=4e-2)

    # 2. Blocked FP8 FusedMoE with act_scale_fmt='ue8m0' (exercises use_qwen4_fp8=True on SM90).
    fp8_spec = FusedMoEBlockedF8BuildSpec(
        top_k=top_k,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        renormalize=False,
        block_size=128,
        ep_size=1,
        ep_group=None,
        output_dtype=torch.bfloat16,
        fp8_dtype=torch.float8_e4m3fn,
        num_max_dispatch_tokens_per_rank=tokens,
        layer_idx=0,
        act_func=None,
        scale_fmt=None,
        act_scale_fmt='ue8m0',
    )
    ref_fp8 = DefaultOpsBackend.build_op(fp8_spec)
    cuda_fp8 = CudaOpsBackend.build_op(fp8_spec)
    fp8_w1 = (torch.randn((num_experts, 2 * ffn_dim, hidden_dim), device='cuda', generator=rng) * 0.4).to(
        torch.float8_e4m3fn)
    fp8_w2 = (torch.randn((num_experts, hidden_dim, ffn_dim), device='cuda', generator=rng) * 0.4).to(
        torch.float8_e4m3fn)
    s1 = torch.full((num_experts, (2 * ffn_dim) // 128, hidden_dim // 128), 0.03, device='cuda', dtype=torch.float32)
    s2 = torch.full((num_experts, hidden_dim // 128, ffn_dim // 128), 0.03, device='cuda', dtype=torch.float32)
    import triton
    from packaging.version import Version

    ref_w1, ref_w2, ref_s1, ref_s2 = ref_fp8.update_weights(fp8_w1.clone(), fp8_w2.clone(), s1.clone(), s2.clone())
    c_w1, c_w2, c_s1, c_s2 = cuda_fp8.update_weights(fp8_w1.clone(), fp8_w2.clone(), s1.clone(), s2.clone())
    assert getattr(cuda_fp8, 'use_qwen4_fp8', False) is (Version(triton.__version__) >= Version('3.7.0'))
    out_fp8_ref = ref_fp8.forward(x, topk_w, topk_ids, ref_w1, ref_s1, ref_w2, ref_s2)
    out_fp8_cuda = cuda_fp8.forward(x, topk_w, topk_ids, c_w1, c_s1, c_w2, c_s2)
    torch.testing.assert_close(out_fp8_cuda, out_fp8_ref, rtol=8e-2, atol=8e-2)

    # 3. SharedMoECombineBuildSpec parity.
    comb_spec = SharedMoECombineBuildSpec(
        num_experts=num_experts, top_k=top_k, hidden_dim=hidden_dim, shared_ffn_dim=ffn_dim)
    ref_comb = DefaultOpsBackend.build_op(comb_spec)
    cuda_comb = CudaOpsBackend.build_op(comb_spec)
    shared = torch.randn((tokens, hidden_dim), device='cuda', dtype=torch.bfloat16, generator=rng)
    gate = torch.randn((tokens, 1), device='cuda', dtype=torch.bfloat16, generator=rng)
    torch.testing.assert_close(
        cuda_comb.combine(out_cuda, shared, gate),
        ref_comb.combine(out_cuda, shared, gate),
        rtol=1e-5,
        atol=1e-5,
    )
    # 4. DefaultOpsBackend standard gate_up layout preserves per-expert (expert_id, shard_id) shard loading.
    from lmdeploy.pytorch.nn.moe.default import FusedMoE

    with monkeypatch.context() as mp:
        mp.setattr('lmdeploy.pytorch.backends.selector._get_backend', lambda: DefaultOpsBackend)
        std_moe = FusedMoE(32, 16, 4, top_k=2, dtype=torch.bfloat16, device='cuda', gate_up_layout='gate_up')
    g_w = torch.randn((16, 32), device='cuda', dtype=torch.bfloat16, generator=rng)
    u_w = torch.randn((16, 32), device='cuda', dtype=torch.bfloat16, generator=rng)
    d_w = torch.randn((32, 16), device='cuda', dtype=torch.bfloat16, generator=rng)
    std_moe.gate_up.weight.weight_loader(std_moe.gate_up.weight, g_w, expert_id=1, shard_id='gate')
    std_moe.gate_up.weight.weight_loader(std_moe.gate_up.weight, u_w, expert_id=1, shard_id='up')
    std_moe.down.weight.weight_loader(std_moe.down.weight, d_w, expert_id=1, shard_id='down')
    torch.testing.assert_close(std_moe.gate_up.weight[1, :16], g_w)
    torch.testing.assert_close(std_moe.gate_up.weight[1, 16:], u_w)
    torch.testing.assert_close(std_moe.down.weight[1], d_w)
    cuda_comb.release_resources()


@pytest.mark.parametrize('is_decoding', [False, True])
@torch.inference_mode()
def test_gated_delta_rule_compact_buildspec_parity(is_decoding):
    rng = torch.Generator(device='cuda').manual_seed(105 + int(is_decoding))
    num_k_heads, num_v_heads = 16, 32
    head_k_dim, head_v_dim = 128, 128
    hidden_size = 2048
    conv_kernel_size = 4
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    conv_dim = 2 * key_dim + val_dim

    seq_lens = [1, 1] if is_decoding else [6, 10]
    total_tokens = sum(seq_lens)

    hidden = torch.randn((1, total_tokens, hidden_size), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.2
    w_qkv = torch.randn((conv_dim, hidden_size), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02
    w_z = torch.randn((val_dim, hidden_size), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02
    w_ba = torch.randn((2 * num_v_heads, hidden_size), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02
    conv_w = torch.randn((conv_dim, 1, conv_kernel_size), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.1
    A_log = torch.randn((num_v_heads,), device='cuda', dtype=torch.float32, generator=rng) * 0.1 - 1.0
    A_log_exp = -torch.exp(A_log)
    dt_bias = torch.randn((num_v_heads,), device='cuda', dtype=torch.float32, generator=rng) * 0.1

    conv_state_init = torch.randn((6, conv_dim, conv_kernel_size - 1), device='cuda', dtype=torch.bfloat16,
                                  generator=rng) * 0.1
    rec_state_init = torch.randn((6, num_v_heads, head_v_dim, head_k_dim), device='cuda', dtype=torch.float32,
                                 generator=rng) * 0.05

    ssm_state_meta = SSMStateMetadata(
        state_ids=torch.tensor([[1, 2], [3, 4]], device='cuda', dtype=torch.int64),
        input_state_ids=torch.tensor([1, 3], device='cuda', dtype=torch.int64),
        output_state_ids=torch.tensor([[2], [4]], device='cuda', dtype=torch.int64),
    )
    if is_decoding:
        ssm_prefill_meta = None
    else:
        ssm_prefill_meta = SSMPrefillMetadata.from_lengths(seq_lens, [0, 10]).to_device('cuda')

    mgr = StepContextManager()
    ctx = SimpleNamespace(
        ssm_state_meta=ssm_state_meta,
        ssm_prefill_meta=ssm_prefill_meta,
        packed_q_lengths=None,
    )
    attn_meta = SimpleNamespace(is_decoding=is_decoding)
    meta_spec = GatedDeltaMetaBuildSpec(indexed_state=True)
    with step_ctx_manager(mgr), mgr.context(ctx):
        meta_ref = DefaultOpsBackend.build_op(meta_spec).forward(
            total_tokens, conv_kernel_size, ssm_state_meta.output_state_ids[:, 0], attn_meta)
        meta_cuda = CudaOpsBackend.build_op(meta_spec).forward(
            total_tokens, conv_kernel_size, ssm_state_meta.output_state_ids[:, 0], attn_meta)

    spec = GatedDeltaRuleBuildSpec(indexed_state=True)
    ref_op = DefaultOpsBackend.build_op(spec)
    cuda_op = CudaOpsBackend.build_op(spec)

    def _fallback_qkvzba(h):
        qkv = F.linear(h, w_qkv)
        z = F.linear(h, w_z).unflatten(-1, (-1, head_v_dim))
        ba = F.linear(h, w_ba)
        b, a = ba.split((num_v_heads, num_v_heads), dim=-1)
        return qkv, z, b, a

    conv_ref, rec_ref = conv_state_init.clone(), rec_state_init.clone()
    conv_cuda, rec_cuda = conv_state_init.clone(), rec_state_init.clone()

    kw = dict(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=conv_kernel_size,
        is_chunk=False,
        fallback_qkvzba_fn=_fallback_qkvzba,
    )
    core_ref, z_ref = ref_op.forward_compact(
        hidden, w_qkv, w_z, w_ba, conv_w, None, 'silu', A_log, A_log_exp, dt_bias, conv_ref, rec_ref, meta_ref, **kw)
    cuda_res = cuda_op.forward_compact(
        hidden, w_qkv, w_z, w_ba, conv_w, None, 'silu', A_log, A_log_exp, dt_bias, conv_cuda, rec_cuda, meta_cuda, **kw)
    if cuda_res is None:
        assert not is_decoding
        pytest.skip('FlashInfer GDN prefill kernel is unavailable')
    core_cuda, z_cuda = cuda_res

    torch.testing.assert_close(z_cuda, z_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(core_cuda, core_ref, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(conv_cuda[[2, 4]], conv_ref[[2, 4]], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(rec_cuda[[2, 4]], rec_ref[[2, 4]], rtol=3e-2, atol=3e-2)
    cuda_op.release_resources()


@pytest.mark.parametrize('rows', [4, 72])
@torch.inference_mode()
def test_gated_residual_buildspec_parity(rows):
    rng = torch.Generator(device='cuda').manual_seed(106 + rows)
    spec = GatedResidualBuildSpec(hidden_size=2048, hc_count=4, hc_lowrank=256, eps=1e-6, use_combine=True,
                                  tiled_norm=True)
    ref_op = DefaultOpsBackend.build_op(spec)
    cuda_op = CudaOpsBackend.build_op(spec)

    hc_norm_w = torch.randn((8192,), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.2
    next_norm_w = torch.randn((8192,), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.2
    down_w = torch.randn((256, 8192), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02
    up_w = torch.randn((8192, 256), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02
    inj_w = torch.randn((4, 8192), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02

    cuda_op.update_weights(down_w, inj_w)

    x = torch.randn((1, rows, 8192), device='cuda', dtype=torch.bfloat16, generator=rng)
    mixed_ref, inj_ref = ref_op.mix(x, hc_norm_w, down_w, up_w, inj_w)
    mixed_cuda, inj_cuda = cuda_op.mix(x, hc_norm_w, down_w, up_w, inj_w)
    torch.testing.assert_close(mixed_cuda, mixed_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(inj_cuda, inj_ref, rtol=2e-2, atol=2e-2)

    block = torch.randn((1, rows, 2048), device='cuda', dtype=torch.bfloat16, generator=rng)
    comb_ref = ref_op.combine(x, block, inj_ref)
    comb_cuda = cuda_op.combine(x, block, inj_ref)
    torch.testing.assert_close(comb_cuda, comb_ref, rtol=1.6e-2, atol=1.6e-2)

    ref_norm_op = DefaultOpsBackend.build_op(
        RMSNormBuildSpec(hidden_size=2048, eps=1e-6, num_groups=4, variant='gemma_tiled', unfolded_offset=True))
    cn_ref, _ = ref_op.combine_and_normalize(x, block, inj_ref, next_norm_w, 1e-6, True)
    cn_cuda, norm_cuda = cuda_op.combine_and_normalize(x, block, inj_ref, next_norm_w, 1e-6, True)
    torch.testing.assert_close(cn_cuda, cn_ref, rtol=1.6e-2, atol=1.6e-2)
    assert norm_cuda is not None
    torch.testing.assert_close(norm_cuda, ref_norm_op.forward(cn_ref, next_norm_w), rtol=2e-2, atol=2e-2)

    down_moe = torch.randn((rows, 8, 2048), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.1
    shared = torch.randn((rows, 2048), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.1
    gate = torch.randn((rows, 1), device='cuda', dtype=torch.bfloat16, generator=rng)
    cm_ref = ref_op.combine_moe(x, down_moe, shared, gate, inj_ref)
    cm_cuda = cuda_op.combine_moe(x, down_moe, shared, gate, inj_ref)
    torch.testing.assert_close(cm_cuda, cm_ref, rtol=2e-2, atol=2e-2)

    cmn_ref, _ = ref_op.combine_moe_and_normalize(x, down_moe, shared, gate, inj_ref, next_norm_w, 1e-6, True)
    cmn_cuda, mn_cuda = cuda_op.combine_moe_and_normalize(x, down_moe, shared, gate, inj_ref, next_norm_w, 1e-6, True)
    torch.testing.assert_close(cmn_cuda, cmn_ref, rtol=2e-2, atol=2e-2)
    assert mn_cuda is not None
    torch.testing.assert_close(mn_cuda, ref_norm_op.forward(cmn_ref, next_norm_w), rtol=2e-2, atol=2e-2)
    cuda_op.release_resources()


@pytest.mark.parametrize('mode', ['short_prefill_4', 'prefill_16', 'decode_1'])
@torch.inference_mode()
def test_ple_buildspec_parity(monkeypatch, mode):
    rng = torch.Generator(device='cuda').manual_seed(107)
    cfg = SimpleNamespace(
        hidden_size=2048,
        hc_count=4,
        num_hidden_layers=4,
        ple_layer_ids=[2],
        ple_embed_dim=128,
        ngram_size=3,
        heads_per_ngram=2,
        ple_conv_kernel_size=4,
        eos_token_id=2,
        vocab_size=256,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=2,
        rms_norm_eps=1e-6,
    )
    with monkeypatch.context() as mp:
        mp.setattr('lmdeploy.pytorch.backends.selector._get_backend', lambda: DefaultOpsBackend)
        ple_ref = Qwen4PLE(cfg, layer_idx=1, dtype=torch.bfloat16, device='cuda')
    with get_device_manager().context(DeviceContext('cuda')):
        ple_cuda = Qwen4PLE(cfg, layer_idx=1, dtype=torch.bfloat16, device='cuda')

    # Initialize identical finite weights on both modules.
    for (name, p_ref), (_, p_cuda) in zip(ple_ref.named_parameters(), ple_cuda.named_parameters(), strict=True):
        val = torch.randn(p_ref.shape, device='cuda', dtype=torch.bfloat16, generator=rng) * 0.05
        p_ref.copy_(val)
        p_cuda.copy_(val)

    is_decode = mode == 'decode_1'
    seq_len = 1 if is_decode else (4 if mode == 'short_prefill_4' else 16)
    input_ids = torch.randint(3, 200, (1, seq_len), device='cuda', dtype=torch.int64, generator=rng)
    hidden = torch.randn((1, seq_len, 8192), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.2

    tok_init = torch.randint(3, 200, (4, 2), device='cuda', dtype=torch.int64, generator=rng)
    conv_init = torch.randn((4, 9, 8192), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.1

    def _make_ctx(tok_buf, conv_buf):
        caches = SimpleNamespace(layer=lambda name, layer_idx: tok_buf if name == PLE_TOKEN_STATE else conv_buf)
        return SimpleNamespace(
            is_decoding=is_decode,
            max_q_seqlen=seq_len,
            q_start_loc=torch.tensor([0], device='cuda', dtype=torch.int32),
            q_seqlens=torch.tensor([seq_len], device='cuda', dtype=torch.int32),
            kv_seqlens=torch.tensor([seq_len + (10 if is_decode else 0)], device='cuda', dtype=torch.int32),
            state_offsets=torch.tensor([1], device='cuda', dtype=torch.int64),
            ssm_state_meta=SSMStateMetadata(
                state_ids=torch.tensor([[1, 2]], device='cuda', dtype=torch.int64),
                input_state_ids=torch.tensor([1], device='cuda', dtype=torch.int64),
                output_state_ids=torch.tensor([[2]], device='cuda', dtype=torch.int64),
            ),
            ssm_prefill_meta=None if is_decode else SSMPrefillMetadata.from_lengths([seq_len], [0]).to_device('cuda'),
            named_state_caches=caches,
        )

    tok_ref, conv_ref = tok_init.clone(), conv_init.clone()
    tok_cuda, conv_cuda = tok_init.clone(), conv_init.clone()

    import lmdeploy.pytorch.kernels.cuda.qwen4_ple as qwen4_ple_mod

    fused_prefill_outputs = []
    orig_try_prefill = qwen4_ple_mod.try_ple_prefill_conv_residual

    def _spy_try_prefill(*args, **kwargs):
        res = orig_try_prefill(*args, **kwargs)
        fused_prefill_outputs.append(res is not None)
        return res

    monkeypatch.setattr(qwen4_ple_mod, 'try_ple_prefill_conv_residual', _spy_try_prefill)

    out_ref = ple_ref(hidden, input_ids, _make_ctx(tok_ref, conv_ref))
    out_cuda = ple_cuda(hidden, input_ids, _make_ctx(tok_cuda, conv_cuda))
    assert fused_prefill_outputs == ([True] if mode == 'prefill_16' else [])

    torch.testing.assert_close(out_cuda, out_ref, rtol=3e-2, atol=3e-2)
    assert torch.equal(tok_cuda[2], tok_ref[2])
    torch.testing.assert_close(conv_cuda[2], conv_ref[2], rtol=2e-2, atol=2e-2)
    ple_cuda.release_resources()


@_FLASHINFER_QSA_SKIP
@pytest.mark.parametrize('mode', ['dense_prefill', 'sparse_prefill', 'sparse_decode'])
@torch.inference_mode()
def test_qsa_attention_buildspec_parity(monkeypatch, mode):
    rng = torch.Generator(device='cuda').manual_seed(108)
    cfg = SimpleNamespace(
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        rms_norm_eps=1e-6,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        rope_parameters={'partial_rotary_factor': 0.25},
        max_position_embeddings=4096,
    )
    mgr = StepContextManager()
    with step_ctx_manager(mgr):
        with monkeypatch.context() as mp:
            mp.setattr('lmdeploy.pytorch.backends.selector._get_backend', lambda: DefaultOpsBackend)
            attn_ref = Qwen4Attention(cfg, dtype=torch.bfloat16, device='cuda')
        with get_device_manager().context(DeviceContext('cuda')):
            attn_cuda = Qwen4Attention(cfg, dtype=torch.bfloat16, device='cuda')

    for (_, p_ref), (_, p_cuda) in zip(attn_ref.named_parameters(), attn_cuda.named_parameters(), strict=True):
        val = torch.randn(p_ref.shape, device='cuda', dtype=torch.bfloat16, generator=rng) * 0.02
        p_ref.copy_(val)
        p_cuda.copy_(val)
    attn_cuda.process_weights_after_loading()

    page_size = 64
    is_sparse = mode != 'dense_prefill'
    is_decode = mode == 'sparse_decode'
    history = 2056 if is_sparse else 16
    q_len = 1 if is_decode else 12
    total_len = history + q_len
    num_pages = (total_len + page_size - 1) // page_size + 2

    k_cache_init = torch.randint(0, 256, (num_pages, page_size, 2, 144), device='cuda', dtype=torch.uint8,
                                 generator=rng)
    # Use clean finite scales in the scale bytes (last 16 bytes of each 144-byte row).
    scale_byte = torch.tensor(0.25, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    k_cache_init[..., 128:] = scale_byte
    v_cache_init = torch.randint(0, 256, (num_pages, page_size, 2, 144), device='cuda', dtype=torch.uint8,
                                 generator=rng)
    v_cache_init[..., 128:] = scale_byte
    idx_cache_init = (torch.randn((num_pages, page_size // 4, 128), device='cuda', generator=rng) * 0.25).to(
        torch.float8_e4m3fn)
    pending_init = torch.randn((num_pages, 1, 3 * 128 + 64), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.1

    block_table = torch.arange(1, num_pages, device='cuda', dtype=torch.int32).unsqueeze(0)
    positions = torch.arange(history, total_len, device='cuda', dtype=torch.int32)
    slots = block_table[0, positions // page_size] * page_size + positions % page_size
    metadata = Qwen4AttentionMetadata(
        positions=positions,
        slots=slots,
        token_to_request=torch.zeros((q_len,), device='cuda', dtype=torch.int32),
        query_starts=torch.tensor([0, q_len], device='cuda', dtype=torch.int32),
        block_table=block_table,
        max_kv_len=total_len,
        max_query_len=q_len,
        is_decoding=is_decode,
        visible_groups=(positions + 1) // 4,
    )

    hidden = torch.randn((1, q_len, 2048), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.2
    angles = torch.randn((q_len, 64), device='cuda', dtype=torch.bfloat16, generator=rng)
    rotary_pos_emb = (angles.cos(), angles.sin())

    def _run(attn, caches):
        cache_view = SimpleNamespace(row=lambda name, row_idx: caches[name])
        for i, name in enumerate(QSA_CACHE_NAMES):
            attn._cache_rows[name] = i
        ctx = SimpleNamespace(is_dummy=False, block_caches=cache_view)
        with step_ctx_manager(mgr), mgr.context(ctx):
            return attn(hidden, rotary_pos_emb, metadata)

    caches_ref = {
        QSA_CACHE_NAMES[0]: k_cache_init.clone(),
        QSA_CACHE_NAMES[1]: v_cache_init.clone(),
        QSA_CACHE_NAMES[2]: idx_cache_init.clone(),
        QSA_CACHE_NAMES[3]: pending_init.clone(),
    }
    caches_cuda = {
        QSA_CACHE_NAMES[0]: k_cache_init.clone(),
        QSA_CACHE_NAMES[1]: v_cache_init.clone(),
        QSA_CACHE_NAMES[2]: idx_cache_init.clone(),
        QSA_CACHE_NAMES[3]: pending_init.clone(),
    }

    out_ref = _run(attn_ref, caches_ref)
    out_cuda = _run(attn_cuda, caches_cuda)

    # Compare outputs AND written KV/index/pending cache state between Default and CUDA backends.
    torch.testing.assert_close(out_cuda, out_ref, rtol=5e-2, atol=5e-2)
    from lmdeploy.pytorch.backends.default.qsa import _dequantize_nvfp4
    written_pages = (slots // page_size).long()
    written_offs = (slots % page_size).long()
    torch.testing.assert_close(
        _dequantize_nvfp4(caches_cuda[QSA_CACHE_NAMES[0]][written_pages, written_offs], 256),
        _dequantize_nvfp4(caches_ref[QSA_CACHE_NAMES[0]][written_pages, written_offs], 256),
        rtol=5e-2,
        atol=5e-2,
    )
    torch.testing.assert_close(
        _dequantize_nvfp4(caches_cuda[QSA_CACHE_NAMES[1]][written_pages, written_offs], 256),
        _dequantize_nvfp4(caches_ref[QSA_CACHE_NAMES[1]][written_pages, written_offs], 256),
        rtol=5e-2,
        atol=5e-2,
    )
    torch.testing.assert_close(
        caches_cuda[QSA_CACHE_NAMES[2]].float(),
        caches_ref[QSA_CACHE_NAMES[2]].float(),
        rtol=1e-1,
        atol=1e-1,
    )
    torch.testing.assert_close(
        caches_cuda[QSA_CACHE_NAMES[3]],
        caches_ref[QSA_CACHE_NAMES[3]],
        rtol=2e-2,
        atol=2e-2,
    )
    attn_cuda.release_resources()


def _tiny_qwen4_config(fp8: bool):
    config = PretrainedConfig(model_type='qwen4_moe', architectures=['Qwen4MoeForConditionalGeneration'],
                              tie_word_embeddings=False)
    config.text_config = PretrainedConfig(
        model_type='qwen4_moe_text',
        dtype='bfloat16',
        hidden_size=256,
        hidden_act='silu',
        num_hidden_layers=2,
        layer_types=['linear_attention', 'full_attention'],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        mamba_ssm_dtype='float32',
        output_gate_type='sigmoid',
        rms_norm_eps=1e-6,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_head_dim=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        partial_rotary_factor=0.25,
        max_position_embeddings=512,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        hc_count=4,
        hc_lowrank=32,
        vocab_size=256,
        bos_token_id=2,
        eos_token_id=2,
        pad_token_id=None,
        ple_layer_ids=[1],
        ngram_size=3,
        ple_embed_dim=128,
        ngram_vocab_size_base=64,
        heads_per_ngram=2,
        ple_conv_kernel_size=4,
        split_ngram_parts=2,
        make_ngram_vocab_size_divisible_by=4,
    )
    if fp8:
        config.quantization_config = dict(quant_method='fp8', activation_scheme='dynamic', weight_block_size=[128, 128])
    return config


@_FLASHINFER_QSA_SKIP
@pytest.mark.parametrize('fp8', [False, True])
@torch.inference_mode()
def test_qwen4_model_parity_and_sleep_wakeup_reload(monkeypatch, fp8):
    cfg = _tiny_qwen4_config(fp8)
    model_config = AutoModelConfigBuilder.build(cfg, device_type='cuda')
    model_config.dtype = torch.bfloat16

    def _build(use_default: bool):
        build_ctx = BuildModelContext(
            language_model_only=True,
            state_cache_is_indexed=model_config.state_cache_is_indexed,
            quant_config=QuantizationConfig.from_config(cfg),
        )
        if use_default:
            with monkeypatch.context() as mp:
                mp.setattr('lmdeploy.pytorch.backends.selector._get_backend', lambda: DefaultOpsBackend)
                return build_patched_model(model_config, device='cuda', build_model_ctx=build_ctx)
        with get_device_manager().context(DeviceContext('cuda')):
            return build_patched_model(model_config, device='cuda', build_model_ctx=build_ctx)

    model_ref = _build(True)
    model_cuda = _build(False)

    rng = torch.Generator(device='cuda').manual_seed(202 + int(fp8))
    for (name, p_ref), (_, p_cuda) in zip(model_ref.named_parameters(), model_cuda.named_parameters(), strict=True):
        if p_ref.dtype == torch.float8_e4m3fn:
            val = (torch.randn(p_ref.shape, device='cuda', generator=rng) * 0.25).to(torch.float8_e4m3fn)
        elif p_ref.dtype == torch.float32:
            val = torch.full(p_ref.shape, 0.05, device='cuda', dtype=torch.float32) if 'scale' in name else (
                torch.randn(p_ref.shape, device='cuda', dtype=torch.float32, generator=rng) * 0.05)
        else:
            val = torch.randn(p_ref.shape, device='cuda', dtype=p_ref.dtype, generator=rng) * 0.02
        if not fp8 and name.endswith('experts.gate_up.weight') and hasattr(p_ref, 'weight_loader'):
            p_ref.weight_loader(p_ref, val)
            p_cuda.weight_loader(p_cuda, val)
        else:
            p_ref.copy_(val)
            p_cuda.copy_(val)
    for (name, b_ref), (_, b_cuda) in zip(model_ref.named_buffers(), model_cuda.named_buffers(), strict=True):
        if 'weight_scale' in name:
            b_ref.fill_(0.05)
            b_cuda.fill_(0.05)

    # Clear pending weight tracking so process_weights_after_loading runs all backend hooks cleanly.
    for m in (model_ref, model_cuda):
        m._pending_weights = {}
        for mod in m.modules():
            if isinstance(mod, Qwen4PLE):
                mod._loaded_weights = (set(dict(mod.named_parameters())) | set(dict(mod.named_buffers()))) - {
                    'ple_embedding.ngram_embedding.weight'}
                mod._loaded_shards = set(range(mod.num_shards))
        process_weights_after_loading(m)

    def _run_model(model, input_ids):
        seq_len = input_ids.numel()
        state_specs = build_state_cache_tensor_specs(model_config.states_shapes, model_config.state_cache_specs)
        state_tensors = ContiguousStateCacheLayout(state_specs).allocate(4, device='cuda').tensor_views
        state_view = NamedCacheView(state_specs, state_tensors)

        cache_cfg = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=4)
        model_config.block_size = cache_cfg.block_size
        block_plan = build_block_cache_plan(
            model_config, cache_cfg, 1, request_collector=lambda ctx: collect_block_cache_requests(model, ctx))
        block_alloc = block_plan.allocate(4, 'cuda')
        block_view = NamedCacheView(block_plan.tensor_specs, block_alloc.tensor_views)
        model.model.layers[1].self_attn.bind_step_meta_group(0)

        block_table = torch.tensor([[1]], device='cuda', dtype=torch.int32)
        positions = torch.arange(seq_len, device='cuda', dtype=torch.int32)
        slots = block_table[0, positions // 64] * 64 + positions % 64
        qsa_meta = Qwen4AttentionMetadata(
            positions=positions,
            slots=slots,
            token_to_request=torch.zeros((seq_len,), device='cuda', dtype=torch.int32),
            query_starts=torch.tensor([0, seq_len], device='cuda', dtype=torch.int32),
            block_table=block_table,
            max_kv_len=seq_len,
            max_query_len=seq_len,
            is_decoding=False,
            visible_groups=(positions + 1) // 4,
        )
        attn_meta = SimpleNamespace(
            is_decoding=False,
            block_offsets=block_table,
            q_start_loc=torch.tensor([0], device='cuda', dtype=torch.int32),
            q_seqlens=torch.tensor([seq_len], device='cuda', dtype=torch.int32),
            kv_seqlens=torch.tensor([seq_len], device='cuda', dtype=torch.int32),
            kernel_metadata=(qsa_meta,),
        )
        ctx = StepContext(
            input_ids=input_ids,
            model_config=model_config,
            cache_config=cache_cfg,
            block_offsets=block_table,
            position_ids=positions.long().unsqueeze(0),
            attention_mask=None,
            q_seqlens=attn_meta.q_seqlens,
            kv_seqlens=attn_meta.kv_seqlens,
            q_start_loc=attn_meta.q_start_loc,
            is_decoding=False,
            max_q_seqlen=seq_len,
            max_kv_seqlen=seq_len,
            sum_kv_seqlen=seq_len,
            attn_metadata=attn_meta,
            kv_caches=None,
            block_caches=block_view,
            named_state_caches=state_view,
            state_offsets=torch.tensor([1], device='cuda', dtype=torch.int64),
            ssm_state_meta=SSMStateMetadata(
                state_ids=torch.tensor([[1, 2]], device='cuda', dtype=torch.int64),
                input_state_ids=torch.tensor([1], device='cuda', dtype=torch.int64),
                output_state_ids=torch.tensor([[2]], device='cuda', dtype=torch.int64),
            ),
            ssm_prefill_meta=SSMPrefillMetadata.from_lengths([seq_len], [0]).to_device('cuda'),
        )
        with step_ctx_manager(model.ctx_mgr), model.ctx_mgr.context(ctx):
            hidden = model(input_ids, ctx.position_ids, attn_meta)
            return model.get_logits(hidden)

    input_ids = torch.tensor([[5, 11, 23, 42, 7, 19]], device='cuda', dtype=torch.int64)
    logits_ref = _run_model(model_ref, input_ids)
    logits_cuda = _run_model(model_cuda, input_ids)
    assert torch.isfinite(logits_cuda).all()
    torch.testing.assert_close(logits_cuda, logits_ref, rtol=8e-2, atol=8e-2)

    # Sleep -> release resources -> wakeup survival check.
    model_cuda.to('cpu')
    model_cuda.reset_cudagraph()
    model_cuda.to('cuda')
    logits_wakeup = _run_model(model_cuda, input_ids)
    torch.testing.assert_close(logits_wakeup, logits_cuda, rtol=1e-2, atol=1e-2)

    # In-place weight reload contract: calling process_weights_after_loading refreshes packed buffers.
    for m in (model_ref, model_cuda):
        m._pending_weights = {}
        for mod in m.modules():
            if isinstance(mod, Qwen4PLE):
                mod._loaded_weights = (set(dict(mod.named_parameters())) | set(dict(mod.named_buffers()))) - {
                    'ple_embedding.ngram_embedding.weight'}
                mod._loaded_shards = set(range(mod.num_shards))
        m.model.layers[0].attn_hyper_connection.input_mix_weight_down.weight.mul_(2.0)
        m.model.layers[0].linear_attn.in_proj_qkv.weight.mul_(1.5)
        m.model.layers[1].self_attn.q_proj.weight.mul_(1.5)
        m.model.layers[0].mlp.gate.weight.mul_(1.5)
        process_weights_after_loading(m)

    logits_ref_mut = _run_model(model_ref, input_ids)
    logits_cuda_mut = _run_model(model_cuda, input_ids)
    assert not torch.equal(logits_cuda_mut, logits_cuda)
    torch.testing.assert_close(logits_cuda_mut, logits_ref_mut, rtol=8e-2, atol=8e-2)


@torch.inference_mode()
def test_packed_weight_caches_prepack_reload_replace_and_lora():
    """Verify all 4 SM90 packed caches pre-pack, preserve addr on reload,
    invalidate on replace, and honor LoRA."""
    from lmdeploy.pytorch.models.qwen4 import Qwen4GatedDeltaNet, Qwen4SparseMoeBlock
    from lmdeploy.pytorch.models.qwen4_hc import Qwen4GatedResidual

    rng = torch.Generator(device='cuda').manual_seed(303)
    with get_device_manager().context(DeviceContext('cuda')):
        # 1. GatedResidual (8192 -> 256 / 4)
        hc_cfg = SimpleNamespace(hidden_size=2048, hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6)
        hc = Qwen4GatedResidual(hc_cfg, torch.bfloat16, 'cuda', use_combine=True, tiled_norm=True)
        for p in hc.parameters():
            p.copy_(torch.randn(p.shape, device='cuda', dtype=p.dtype, generator=rng) * 0.02)
        hc.process_weights_after_loading()
        assert hc.impl._packed_down_inject is not None
        hc_ptr = hc.impl._packed_down_inject.data_ptr()
        x_hc = torch.randn((1, 4, 8192), device='cuda', dtype=torch.bfloat16, generator=rng)
        m0, i0 = hc.mix(x_hc)
        # In-place reload + process_weights_after_loading updates values while preserving packed buffer address.
        hc.input_mix_weight_down.weight.mul_(2.0)
        hc.process_weights_after_loading()
        assert hc.impl._packed_down_inject.data_ptr() == hc_ptr
        m1, _ = hc.mix(x_hc)
        assert not torch.equal(m1, m0)
        # Out-of-place Parameter replacement under inference_mode auto-invalidates via (data_ptr, _cdata).
        hc.input_mix_weight_down.weight = torch.nn.Parameter(
            hc.input_mix_weight_down.weight.clone().mul_(0.5), requires_grad=False)
        m2, _ = hc.mix(x_hc)
        torch.testing.assert_close(m2, m0, rtol=1e-3, atol=1e-3)
        # LoRA adapter attached on HC linear bypasses raw-weight packed path and invokes BaseLinear._forward_lora.
        lora_calls = []

        class _AddHalfAdapter(torch.nn.Module):
            def forward(self, x, out):
                lora_calls.append(1)
                return out + 0.5

        hc.input_mix_weight_down.lora_adapters['dummy'] = _AddHalfAdapter()
        m_lora, _ = hc.mix(x_hc)
        assert lora_calls == [1] and not torch.equal(m_lora, m2)

        # 2. QSAAttention (2048 -> Q/K/V/idx; requires FlashInfer >= 0.7.6 qsa_sparse_paged_attention)
        if _has_flashinfer_qsa():
            qsa_cfg = SimpleNamespace(
                hidden_size=2048, num_attention_heads=16, num_key_value_heads=2, head_dim=256, rms_norm_eps=1e-6,
                indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_compress_ratio=4,
                indexer_budget=2048, rope_parameters={'partial_rotary_factor': 0.25}, max_position_embeddings=4096)
            mgr = StepContextManager()
            with step_ctx_manager(mgr):
                qsa = Qwen4Attention(qsa_cfg, dtype=torch.bfloat16, device='cuda')
            for p in qsa.parameters():
                p.copy_(torch.randn(p.shape, device='cuda', dtype=p.dtype, generator=rng) * 0.02)
            qsa.process_weights_after_loading()
            assert qsa.impl._qkv_idx_weight is not None
            qsa_ptr = qsa.impl._qkv_idx_weight.data_ptr()
            q_before = qsa.impl._qkv_idx_weight[:qsa.q_proj.weight.size(0)].clone()
            qsa.q_proj.weight.mul_(2.0)
            qsa.process_weights_after_loading()
            assert qsa.impl._qkv_idx_weight.data_ptr() == qsa_ptr
            torch.testing.assert_close(qsa.impl._qkv_idx_weight[:qsa.q_proj.weight.size(0)], q_before * 2.0)
            # Parameter replacement under inference_mode refreshes automatically.
            qsa.q_proj.weight = torch.nn.Parameter(q_before.clone(), requires_grad=False)
            packed = qsa.impl._get_packed_qkv_idx(qsa.q_proj, qsa.k_proj, qsa.v_proj, qsa.indexer.index_qk_proj)
            torch.testing.assert_close(packed[:q_before.size(0)], q_before)
            qsa.release_resources()

        # 3. GatedDeltaNet (pre-packed in process_weights_after_loading)
        gdn_cfg = SimpleNamespace(
            hidden_size=2048, linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
            linear_value_head_dim=128, linear_conv_kernel_dim=4, rms_norm_eps=1e-6, output_gate_type='sigmoid',
            hidden_act='silu', dtype='bfloat16')
        gdn = Qwen4GatedDeltaNet(gdn_cfg, layer_idx=0, dtype=torch.bfloat16, device='cuda',
                                 output_gate_activation='sigmoid')
        for p in gdn.parameters():
            p.copy_(torch.randn(p.shape, device='cuda', dtype=p.dtype, generator=rng) * 0.02)
        gdn.process_weights_after_loading()
        assert gdn.gated_delta.impl._packed_qkvzba is not None
        gdn_ptr = gdn.gated_delta.impl._packed_qkvzba.data_ptr()
        qkv_before = gdn.gated_delta.impl._packed_qkvzba[:gdn.in_proj_qkv.weight.size(0)].clone()
        gdn.in_proj_qkv.weight.mul_(2.0)
        gdn.process_weights_after_loading()
        assert gdn.gated_delta.impl._packed_qkvzba.data_ptr() == gdn_ptr
        torch.testing.assert_close(gdn.gated_delta.impl._packed_qkvzba[:qkv_before.size(0)], qkv_before * 2.0)
        gdn.release_resources()

        # 4. SharedMoECombine (FP8 pre-packed + LoRA bypass; requires Triton >= 3.7.0 SM90 router)
        from lmdeploy.pytorch.backends.cuda.moe.router import _sm90_router

        has_sm90_router = _sm90_router(torch.device('cuda')) is not None
        moe_cfg = SimpleNamespace(
            hidden_size=2048, moe_intermediate_size=512, shared_expert_intermediate_size=512,
            num_experts=256, num_experts_per_tok=8, hidden_act='silu',
            quantization_config=dict(
                quant_method='fp8',
                activation_scheme='dynamic',
                weight_block_size=[128, 128],
                modules_to_not_convert=['shared_expert.gate_up_proj', 'shared_expert.down_proj'],
            ))
        fp8_qcfg = QuantizationConfig.from_config(moe_cfg)
        with build_model_context(BuildModelContext(quant_config=fp8_qcfg)):
            moe = Qwen4SparseMoeBlock(moe_cfg, layer_idx=0, dtype=torch.bfloat16, device='cuda', is_tp=False)
        for p in (moe.gate.weight, moe.shared_expert.gate_up_proj.weight, moe.shared_expert.down_proj.weight,
                  moe.shared_expert_gate.weight):
            p.copy_(torch.randn(p.shape, device='cuda', dtype=p.dtype, generator=rng) * 0.02)
        moe.process_weights_after_loading()
        if has_sm90_router:
            assert moe.shared_combine.impl._packed_gate_shared is not None
            moe_ptr = moe.shared_combine.impl._packed_gate_shared.data_ptr()
            g_before = moe.shared_combine.impl._packed_gate_shared[:256].clone()
            moe.gate.weight.mul_(2.0)
            moe.process_weights_after_loading()
            assert moe.shared_combine.impl._packed_gate_shared.data_ptr() == moe_ptr
            torch.testing.assert_close(moe.shared_combine.impl._packed_gate_shared[:256], g_before * 2.0)
        else:
            assert moe.shared_combine.impl._packed_gate_shared is None
        # LoRA adapter attached on shared_expert_gate causes _plain_weight -> None so packed path is bypassed.
        moe.shared_expert_gate.lora_adapters['dummy'] = torch.nn.Identity()
        assert moe._combine_kwargs()['shared_gate_weight'] is None
        moe.release_resources()

        # 5. Full 2-layer SM90-geometry model: empty_init pre-packs immediately, reset_cudagraph preserves buffers,
        #    .to('cpu') releases all 4 packed caches, and .to('cuda') re-packs them.
        if _has_flashinfer_qsa():
            sm90_cfg = _tiny_qwen4_config(fp8=True)
            for k, v in dict(
                hidden_size=2048,
                linear_num_key_heads=16,
                linear_num_value_heads=32,
                max_position_embeddings=4096,
                num_experts=256,
                num_experts_per_tok=8,
                moe_intermediate_size=512,
                shared_expert_intermediate_size=512,
                hc_lowrank=256,
                ple_layer_ids=[],
            ).items():
                setattr(sm90_cfg.text_config, k, v)
            from lmdeploy.pytorch.models.qwen4 import Qwen4MoeForConditionalGeneration

            sm90_mc = AutoModelConfigBuilder.build(sm90_cfg, device_type='cuda')
            sm90_mc.dtype = torch.bfloat16
            sm90_bctx = BuildModelContext(
                language_model_only=True,
                state_cache_is_indexed=sm90_mc.state_cache_is_indexed,
                quant_config=Qwen4MoeForConditionalGeneration.update_quant_config(
                    QuantizationConfig.from_config(sm90_cfg)),
            )
            m_empty = build_patched_model(sm90_mc, device='cuda', build_model_ctx=sm90_bctx)
            hc_m = m_empty.model.layers[0].attn_hyper_connection
            gdn_m = m_empty.model.layers[0].linear_attn
            qsa_m = m_empty.model.layers[1].self_attn
            moe_m = m_empty.model.layers[0].mlp
            ptrs = (
                hc_m.impl._packed_down_inject.data_ptr(),
                gdn_m.gated_delta.impl._packed_qkvzba.data_ptr(),
                qsa_m.impl._qkv_idx_weight.data_ptr(),
                moe_m.shared_combine.impl._packed_gate_shared.data_ptr() if has_sm90_router else None,
            )
            m_empty.reset_cudagraph()
            assert (
                hc_m.impl._packed_down_inject.data_ptr(),
                gdn_m.gated_delta.impl._packed_qkvzba.data_ptr(),
                qsa_m.impl._qkv_idx_weight.data_ptr(),
                moe_m.shared_combine.impl._packed_gate_shared.data_ptr() if has_sm90_router else None,
            ) == ptrs
            m_empty.to('cpu')
            assert (
                hc_m.impl._packed_down_inject is None
                and gdn_m.gated_delta.impl._packed_qkvzba is None
                and qsa_m.impl._qkv_idx_weight is None
                and moe_m.shared_combine.impl._packed_gate_shared is None
            )
            m_empty.to('cuda')
            assert (
                hc_m.impl._packed_down_inject is not None
                and gdn_m.gated_delta.impl._packed_qkvzba is not None
                and qsa_m.impl._qkv_idx_weight is not None
                and ((moe_m.shared_combine.impl._packed_gate_shared is not None) if has_sm90_router
                     else (moe_m.shared_combine.impl._packed_gate_shared is None))
            )
            m_empty._release_backend_resources()
            del m_empty


def test_update_params_refreshes_graphs_and_non_cuda_rejects_indexed_gdn(monkeypatch):
    """Verify legacy update_params refreshes captured graphs and Ascend/MACA
    reject indexed GDN specs."""
    from multiprocessing.reduction import ForkingPickler

    import pybase64

    from lmdeploy.pytorch.backends.ascend.op_backend import AscendOpsBackend
    from lmdeploy.pytorch.backends.causal_conv1d import CausalConv1dBuildSpec
    from lmdeploy.pytorch.backends.maca.op_backend import MacaOpsBackend
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    for backend_cls in (AscendOpsBackend, MacaOpsBackend):
        for spec in (
            CausalConv1dBuildSpec(indexed_state=True),
            GatedDeltaMetaBuildSpec(indexed_state=True),
            GatedDeltaRuleBuildSpec(indexed_state=True),
        ):
            with pytest.raises(NotImplementedError):
                backend_cls.build_op(spec)

    # Simulate BaseModelAgent.update_params(finished=True) and assert _refresh_updated_graphs() is called.
    refreshed = []
    post_loaded = []

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    agent = object.__new__(BaseModelAgent)
    agent.all_context = lambda: _DummyCtx()
    agent.dist_config = SimpleNamespace(world_size=1)
    agent.patched_model = SimpleNamespace(get_model=lambda: SimpleNamespace(load_weights=lambda w: list(w)))
    agent.spec_agent = SimpleNamespace(get_model=lambda: None)
    agent._update_params_ipc_event = None
    agent._update_params_ipc_tensor = None
    agent._begin_rl_store_weight_update = lambda: None
    agent._split_updated_weights = lambda w: (w, [])
    agent._refresh_updated_graphs = lambda: refreshed.append(True)
    agent._rl_store_versioning_enabled = lambda: False
    agent._advance_rl_store_weight_version = lambda **kw: None
    monkeypatch.setattr(agent_mod, 'process_weights_after_loading', lambda m: post_loaded.append(m))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)

    payload = pybase64.b64encode(ForkingPickler.dumps([])).decode()
    req = SimpleNamespace(serialized_named_tensors=payload, load_format=None, finished=True, weight_version=None)
    agent.update_params(req)
    assert len(post_loaded) == 1 and refreshed == [True]

    # Independent DP instance (world_size=2, attn_tp=1, RL Store off, DeepEP off) must NOT trigger global gather.
    from lmdeploy.pytorch.backends.deepep_state import get_deepep_state

    gather_calls = []
    agent.dist_config = SimpleNamespace(world_size=2, attn_tp=1)
    agent.dist_ctx = SimpleNamespace(rank=0, cpu_group=object(), attn_tp_group=SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(get_deepep_state(), 'enabled', lambda: False)

    def _fake_all_gather(output, val, group=None):
        gather_calls.append(group)
        output[0] = val
        output[1] = (None, 'ValueError: malformed peer ipc')

    monkeypatch.setattr(agent_mod.dist, 'all_gather_object', _fake_all_gather)
    refreshed.clear()
    agent._rl_store_versioning_enabled = lambda: False
    agent.update_params(req)
    assert gather_calls == [] and refreshed == [True]

    # Multi-rank asymmetric failure (RL Store on, OR DeepEP on): rank 0 succeeds _apply_bucket()
    # while rank 1 reports an error. Rank 0 must skip _refresh_updated_graphs() (avoiding DeepEP barrier deadlock).
    for rl_enabled, deepep_enabled in ((True, False), (False, True)):
        refreshed.clear()
        voted_errors = []
        gather_calls.clear()
        agent._rl_store_versioning_enabled = lambda enabled=rl_enabled: enabled
        monkeypatch.setattr(get_deepep_state(), 'enabled', lambda enabled=deepep_enabled: enabled)

        def _fake_advance(**kw):
            voted_errors.append(kw['local_error'])
            raise RuntimeError('RL Store weight update failed on rank 1: ValueError: malformed peer ipc')

        agent._advance_rl_store_weight_version = _fake_advance
        with pytest.raises(RuntimeError, match='rank 1'):
            agent.update_params(req)
        assert len(gather_calls) == 1 and refreshed == []
        if rl_enabled:
            assert voted_errors == [None]
        else:
            assert voted_errors == []


@torch.inference_mode()
def test_ue8m0_fallback_and_linear_scoping_and_lora_reload(monkeypatch):
    """Verify P1-3 UE8M0 fallback, P2-1 LoRA base reload/naming, and P2-2
    LinearBuildSpec small_m_fastpath scoping."""
    from lmdeploy.pytorch.backends.cuda.linear import CudaLinearImpl
    from lmdeploy.pytorch.backends.cuda.moe import blocked_fp8 as cuda_fp8_mod
    from lmdeploy.pytorch.backends.default.linear import DefaultLinearImpl
    from lmdeploy.pytorch.backends.linear import LinearBuildSpec
    from lmdeploy.pytorch.nn.linear import LoRA

    # 1. P2-2: Non-Qwen4 LinearBuildSpec (small_m_fastpath=False) and deterministic mode stay on DefaultLinearImpl.
    assert type(CudaOpsBackend.build_op(LinearBuildSpec(2048, 248320, False, torch.bfloat16))) is DefaultLinearImpl
    assert type(CudaOpsBackend.build_op(
        LinearBuildSpec(2048, 248320, False, torch.bfloat16, small_m_fastpath=True),
        enable_deterministic=True,
    )) is DefaultLinearImpl
    assert type(CudaOpsBackend.build_op(
        LinearBuildSpec(2048, 248320, False, torch.bfloat16, small_m_fastpath=True),
        enable_deterministic=False,
    )) is CudaLinearImpl

    # 2. P1-3: TritonFusedMoEBlockedF8Impl fallback (use_qwen4_fp8=False) preserves act_scale_fmt='ue8m0'.
    from lmdeploy.pytorch.kernels.cuda.moe import blocked_fp8 as kernel_fp8_mod
    rng = torch.Generator(device='cuda').manual_seed(404)
    fp8_spec = FusedMoEBlockedF8BuildSpec(
        top_k=2, num_experts=4, hidden_dim=256, renormalize=False, block_size=128,
        ep_size=1, ep_group=None, output_dtype=torch.bfloat16, fp8_dtype=torch.float8_e4m3fn,
        num_max_dispatch_tokens_per_rank=4, layer_idx=0, act_func=None, scale_fmt=None,
        act_scale_fmt='ue8m0',
    )
    ref_fp8 = DefaultOpsBackend.build_op(fp8_spec)
    cuda_fp8 = CudaOpsBackend.build_op(fp8_spec)
    assert cuda_fp8.use_qwen4_fp8 is False
    seen_quant_calls = []
    orig_backend_quant = cuda_fp8_mod.quant_fp8
    orig_kernel_quant = kernel_fp8_mod.quant_fp8

    def _spy_backend_quant(*args, **kwargs):
        seen_quant_calls.append(('stage1', kwargs.get('scale_fmt'), kwargs.get('ue8m0_min_scale')))
        return orig_backend_quant(*args, **kwargs)

    def _spy_kernel_quant(*args, **kwargs):
        seen_quant_calls.append(('stage2', kwargs.get('scale_fmt'), kwargs.get('ue8m0_min_scale')))
        return orig_kernel_quant(*args, **kwargs)

    monkeypatch.setattr(cuda_fp8_mod, 'quant_fp8', _spy_backend_quant)
    monkeypatch.setattr(kernel_fp8_mod, 'quant_fp8', _spy_kernel_quant)
    x = torch.randn((4, 256), device='cuda', dtype=torch.bfloat16, generator=rng) * 0.2
    w1 = (torch.randn((4, 256, 256), device='cuda', generator=rng) * 0.3).to(torch.float8_e4m3fn)
    w2 = (torch.randn((4, 256, 128), device='cuda', generator=rng) * 0.3).to(torch.float8_e4m3fn)
    s1 = torch.full((4, 2, 2), 0.04, device='cuda', dtype=torch.float32)
    s2 = torch.full((4, 2, 1), 0.04, device='cuda', dtype=torch.float32)
    tw = torch.full((4, 2), 0.5, device='cuda', dtype=torch.float32)
    tids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], device='cuda', dtype=torch.long)
    out_ref = ref_fp8.forward(x, tw, tids, w1, s1, w2, s2)
    out_cuda = cuda_fp8.forward(x, tw, tids, w1, s1, w2, s2)
    assert seen_quant_calls == [('stage1', 'ue8m0', 1e-10), ('stage2', 'ue8m0', 1e-10)]
    torch.testing.assert_close(out_cuda, out_ref, rtol=8e-2, atol=8e-2)

    # 2b. P2-A: DeepSeek-V3.1/V3.2 (scale_fmt='ue8m0', act_scale_fmt=None) keeps stage-1 UE8M0 without
    # Qwen4's 1e-10 floor and preserves standard dynamic FP8 stage-2 quantization (no precise_silu / UE8M0).
    seen_quant_calls.clear()
    ds_spec = FusedMoEBlockedF8BuildSpec(
        top_k=2, num_experts=4, hidden_dim=256, renormalize=False, block_size=128,
        ep_size=1, ep_group=None, output_dtype=torch.bfloat16, fp8_dtype=torch.float8_e4m3fn,
        num_max_dispatch_tokens_per_rank=4, layer_idx=0, act_func=None, scale_fmt='ue8m0',
        act_scale_fmt=None,
    )
    ds_cuda = CudaOpsBackend.build_op(ds_spec)
    ds_cuda.forward(x, tw, tids, w1, s1, w2, s2)
    assert seen_quant_calls == [('stage1', 'ue8m0', None), ('stage2', None, None)]

    # 3. P2-1: Attaching real LoRA adapters + language_model LoRA keys + real
    #    base checkpoint reload via m.load_weights(...) succeeds, including a
    #    missing-shard negative case and verifying LoRA weights stay intact.
    cfg = _tiny_qwen4_config(fp8=False)
    mc = AutoModelConfigBuilder.build(cfg, device_type='cuda')
    mc.dtype = torch.bfloat16
    bctx = BuildModelContext(language_model_only=True, state_cache_is_indexed=mc.state_cache_is_indexed)
    with monkeypatch.context() as mp:
        mp.setattr('lmdeploy.pytorch.backends.selector._get_backend', lambda: DefaultOpsBackend)
        m = build_patched_model(mc, device='cpu', build_model_ctx=bctx)

    def _build_tiny_checkpoint(model, fill_val: float) -> list[tuple[str, torch.Tensor]]:
        items: list[tuple[str, torch.Tensor]] = []
        params = dict(model.named_parameters())
        for ckpt_key, target in model._weight_targets().items():
            param = params[target.parameter]
            shape = param.shape
            if target.shard_id in ('a', 'b') or target.shard_id in (0, 1):
                shape = (shape[0] // 2, *shape[1:])
            elif target.expert_id is not None:
                shape = shape[1:]
                if target.shard_id in ('gate', 'up'):
                    shape = (shape[0] // 2, *shape[1:])
            tensor = torch.full(shape, fill_val, dtype=param.dtype)
            if ckpt_key.startswith('model.'):
                ckpt_key = 'model.language_model.' + ckpt_key.removeprefix('model.')
            items.append((ckpt_key, tensor))
        for layer_idx, layer in enumerate(model.model.layers):
            if layer.ple is None:
                continue
            ple = layer.ple
            ple_prefix = f'model.language_model.layers.{layer_idx}.ple.'
            for pname, param in ple.named_parameters():
                if '.lora_adapters.' in pname or pname == 'ple_embedding.ngram_embedding.weight':
                    continue
                items.append((ple_prefix + pname, torch.full_like(param, fill_val)))
            for bname, buf in ple.named_buffers():
                if bname == 'ple_embedding.ngram_heads_vocab_sizes':
                    # Use valid positive sizes summing within the table row count.
                    head_rows = ple._table_rows // buf.numel()
                    items.append((ple_prefix + bname, torch.full_like(buf, head_rows)))
                elif bname == 'ple_embedding.ngram_heads_offsets':
                    head_rows = ple._table_rows // buf.numel()
                    items.append((ple_prefix + bname,
                                  torch.arange(buf.numel(), dtype=buf.dtype) * head_rows))
                else:
                    items.append((ple_prefix + bname, buf.clone()))
            emb_w = ple.ple_embedding.ngram_embedding.weight
            for shard_idx in range(ple.num_shards):
                shard = torch.full((ple._shard_rows, emb_w.shape[1]), fill_val, dtype=emb_w.dtype)
                items.append((f'{ple_prefix}ple_embedding.ngram_embedding.shard_{shard_idx}.weight', shard))
        return items

    # Round 1: full base checkpoint load through m.load_weights(...).
    m.load_weights(_build_tiny_checkpoint(m, 0.05))
    process_weights_after_loading(m)
    torch.testing.assert_close(
        m.model.layers[1].self_attn.q_proj.weight,
        torch.full_like(m.model.layers[1].self_attn.q_proj.weight, 0.05),
    )

    # Attach real LoRA adapters on both attention and PLE projections.
    target_lin = m.model.layers[1].self_attn.q_proj
    lora = LoRA(
        target_lin.in_features, target_lin.out_features,
        ranks=torch.tensor([0, 4]), scalings=torch.tensor([1.0, 2.0]),
        lora_a=torch.zeros((4, target_lin.in_features), dtype=torch.bfloat16),
        lora_b=torch.zeros((4, target_lin.out_features), dtype=torch.bfloat16),
        base_slice=slice(0, target_lin.out_features), ctx_mgr=m.ctx_mgr, colwise=True, is_tp=False,
    )
    target_lin.lora_adapters['q_proj'] = lora
    ple_lin = m.model.layers[0].ple.key_proj
    ple_lora = LoRA(
        ple_lin.in_features, ple_lin.out_features,
        ranks=torch.tensor([0, 4]), scalings=torch.tensor([1.0, 2.0]),
        lora_a=torch.zeros((4, ple_lin.in_features), dtype=torch.bfloat16),
        lora_b=torch.zeros((4, ple_lin.out_features), dtype=torch.bfloat16),
        base_slice=slice(0, ple_lin.out_features), ctx_mgr=m.ctx_mgr, colwise=True, is_tp=False,
    )
    ple_lin.lora_adapters['key_proj'] = ple_lora

    a_val = torch.ones((4, target_lin.in_features), dtype=torch.bfloat16)
    b_val = torch.full((target_lin.out_features, 4), 2.0, dtype=torch.bfloat16)
    ple_a_val = torch.full((4, ple_lin.in_features), 3.0, dtype=torch.bfloat16)
    ple_b_val = torch.full((ple_lin.out_features, 4), 4.0, dtype=torch.bfloat16)
    m.load_lora_weights([
        ('base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight', a_val),
        ('model.language_model.layers.1.self_attn.q_proj.lora_B.weight', b_val),
        ('base_model.model.language_model.layers.0.ple.key_proj.lora_A.weight', ple_a_val),
        ('base_model.model.language_model.layers.0.ple.key_proj.lora_B.weight', ple_b_val),
    ], adapter_id=1)
    torch.testing.assert_close(lora.lora_A, a_val)
    torch.testing.assert_close(lora.lora_B, b_val.t())
    torch.testing.assert_close(ple_lora.lora_A, ple_a_val)
    torch.testing.assert_close(ple_lora.lora_B, ple_b_val.t())

    # Round 2: reload a distinct base checkpoint with LoRA attached.
    assert not any('.lora_adapters.' in k for k in m._weight_targets())
    round2 = _build_tiny_checkpoint(m, 0.125)
    omitted = [item for item in round2 if item[0].endswith('ngram_embedding.shard_1.weight')]
    assert len(omitted) == 1
    m.load_weights([item for item in round2 if item[0] != omitted[0][0]])
    with pytest.raises(ValueError, match='Missing Qwen4 PLE weights'):
        process_weights_after_loading(m)
    m.load_weights(omitted)
    process_weights_after_loading(m)
    # Base parameters updated to 0.125 while LoRA tensors stayed intact.
    torch.testing.assert_close(target_lin.weight, torch.full_like(target_lin.weight, 0.125))
    torch.testing.assert_close(ple_lin.weight, torch.full_like(ple_lin.weight, 0.125))
    emb_w = m.model.layers[0].ple.ple_embedding.ngram_embedding.weight
    torch.testing.assert_close(emb_w, torch.full_like(emb_w, 0.125))
    torch.testing.assert_close(lora.lora_A, a_val)
    torch.testing.assert_close(lora.lora_B, b_val.t())
    torch.testing.assert_close(ple_lora.lora_A, ple_a_val)
    torch.testing.assert_close(ple_lora.lora_B, ple_b_val.t())


@torch.inference_mode()
def test_router_and_shared_combine_strided_views_fallback_parity():
    """Verify non-unit-stride router logits and non-contiguous combine inputs
    fall back accurately."""
    router_spec = SoftmaxTopKBuildSpec(top_k=8, dim=-1, renormalize=True, deterministic_tie_break=True)
    ref_router = DefaultOpsBackend.build_op(router_spec)
    cuda_router = CudaOpsBackend.build_op(router_spec)

    # Exact strided-view reproducer: view[:, ::2] is all zeros while odd columns
    # in base hold 10. Deterministic tie-breaking must pick experts 0..7.
    base = torch.zeros((2, 512), device='cuda', dtype=torch.bfloat16)
    base[:, 1:16:2] = 10
    view = base[:, ::2]
    ref_s, ref_w, ref_ids = ref_router.forward_logits(view)
    cuda_s, cuda_w, cuda_ids = cuda_router.forward_logits(view)
    assert cuda_ids.tolist() == [list(range(8)), list(range(8))]
    torch.testing.assert_close(cuda_ids, ref_ids)
    torch.testing.assert_close(cuda_w, ref_w, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(cuda_s, ref_s, rtol=1e-5, atol=1e-5)

    fw_ref_w, fw_ref_ids = ref_router.forward(view)
    fw_cuda_w, fw_cuda_ids = cuda_router.forward(view)
    torch.testing.assert_close(fw_cuda_ids, fw_ref_ids)
    torch.testing.assert_close(fw_cuda_w, fw_ref_w, rtol=1e-5, atol=1e-5)

    scores_base = torch.full((2, 512), 1.0 / 256.0, device='cuda', dtype=torch.float32)
    scores_base[:, 1:16:2] = 1.0
    scores_view = scores_base[:, ::2]
    rs_ref_w, rs_ref_ids = ref_router.route_scores(scores_view)
    rs_cuda_w, rs_cuda_ids = cuda_router.route_scores(scores_view)
    assert rs_cuda_ids.tolist() == [list(range(8)), list(range(8))]
    torch.testing.assert_close(rs_cuda_ids, rs_ref_ids)
    torch.testing.assert_close(rs_cuda_w, rs_ref_w, rtol=1e-5, atol=1e-5)

    # Strided down / shared / gate inputs to combine_routes and combine must
    # match DefaultSharedMoECombineImpl.
    rng = torch.Generator(device='cuda').manual_seed(707)
    comb_spec = SharedMoECombineBuildSpec(num_experts=256, top_k=8, hidden_dim=2048, shared_ffn_dim=512)
    ref_comb = DefaultOpsBackend.build_op(comb_spec)
    cuda_comb = CudaOpsBackend.build_op(comb_spec)

    down_base = torch.randn((2, 8, 4096), device='cuda', dtype=torch.bfloat16, generator=rng)
    shared_base = torch.randn((2, 4096), device='cuda', dtype=torch.bfloat16, generator=rng)
    gate_base = torch.randn((2, 16), device='cuda', dtype=torch.bfloat16, generator=rng)
    down_contig = down_base[:, :, :2048].contiguous()
    shared_strided = shared_base[:, ::2]
    down_strided = down_base[:, :, ::2]
    gate_strided = gate_base[:, :1]

    torch.testing.assert_close(
        cuda_comb.combine_routes(down_contig, shared_strided, gate_strided),
        ref_comb.combine_routes(down_contig, shared_strided, gate_strided),
        rtol=1e-4,
        atol=1e-4,
    )
    torch.testing.assert_close(
        cuda_comb.combine_routes(down_strided, shared_base[:, :2048].contiguous(), gate_strided),
        ref_comb.combine_routes(down_strided, shared_base[:, :2048].contiguous(), gate_strided),
        rtol=1e-4,
        atol=1e-4,
    )
    torch.testing.assert_close(
        cuda_comb.combine(shared_strided, shared_base[:, :2048].contiguous(), gate_strided),
        ref_comb.combine(shared_strided, shared_base[:, :2048].contiguous(), gate_strided),
        rtol=1e-4,
        atol=1e-4,
    )
    cuda_comb.release_resources()
