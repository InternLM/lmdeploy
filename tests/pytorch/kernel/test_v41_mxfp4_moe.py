# Copyright (c) OpenMMLab. All rights reserved.
"""Unit and CUDA tests for DeepSeek-V4.1 MXFP4 MoE backends (C7)."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.cuda.moe import v41_mxfp4 as v41
from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4BuildSpec
from lmdeploy.pytorch.config import TPMode

_FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_HAS_SM90 = v41.is_sm90_cuda()
_HAS_FLASHINFER = v41.is_flashinfer_mxfp4_available()
_HAS_HUMMING = v41.is_humming_kernels_available()


def _make_mxfp4(
    num_experts: int,
    rows: int,
    cols: int,
    *,
    device: str | torch.device = 'cuda',
    exp_min: int = -5,
    exp_max: int = -1,
    seed: int = 0,
    need_dense: bool = True,
):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    packed_u8 = torch.randint(0, 256, (num_experts, rows, cols // 2), generator=gen, dtype=torch.uint8).to(device)
    exps = torch.randint(exp_min, exp_max + 1, (num_experts, rows, cols // 32), generator=gen, dtype=torch.int32).to(
        device
    )
    scale_e8 = torch.pow(torch.full((), 2.0, device=device), exps).to(torch.float8_e8m0fnu)
    packed_i8 = packed_u8.view(torch.int8)
    if not need_dense:
        return None, packed_i8, scale_e8
    low = (packed_u8 & 0x0F).long()
    high = ((packed_u8 >> 4) & 0x0F).long()
    codes = torch.stack([low, high], dim=-1).flatten(-2)
    dense = _FP4_TABLE.to(device)[codes] * scale_e8.float().repeat_interleave(32, dim=-1)
    return dense, packed_i8, scale_e8


def _ref_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_dense: torch.Tensor,
    w2_dense: torch.Tensor,
    *,
    swiglu_limit: float = 0.0,
    expert_offset: int = 0,
) -> torch.Tensor:
    num_tokens = x.size(0)
    top_k = topk_ids.size(1)
    num_local = w1_dense.size(0)
    half = w1_dense.size(1) // 2
    out = torch.zeros((num_tokens, w2_dense.size(1)), dtype=torch.float32, device=x.device)
    for t in range(num_tokens):
        for k in range(top_k):
            local_e = int(topk_ids[t, k].item()) - expert_offset
            if 0 <= local_e < num_local:
                gu = x[t].float() @ w1_dense[local_e].T
                gate, up = gu[:half], gu[half:]
                if swiglu_limit > 0:
                    gate = torch.clamp(gate, max=swiglu_limit)
                    up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)
                act = F.silu(gate) * up
                out[t] += topk_weights[t, k].float() * (act @ w2_dense[local_e].T)
    return out


def _cos_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    denom = (af.square() + bf.square()).sum()
    if denom.item() == 0.0:
        return 0.0
    return (1.0 - 2.0 * (af * bf).sum() / denom).item()


def _load_layer_weights(layer, w1_i8: torch.Tensor, s1_e8: torch.Tensor, w2_i8: torch.Tensor, s2_e8: torch.Tensor):
    num_local = w1_i8.size(0)
    half = w1_i8.size(1) // 2
    offset = layer.expert_offset
    for le in range(num_local):
        ge = offset + le
        layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[le, :half], expert_id=ge, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[le, half:], expert_id=ge, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[le, :half], expert_id=ge, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[le, half:], expert_id=ge, shard_id='up')
        layer.down.weight_loader(layer.down.weight, w2_i8[le], expert_id=ge, shard_id='down')
        layer.down.scale_loader(layer.down.scale, s2_e8[le], expert_id=ge, shard_id='down')


def _patch_dist(monkeypatch, *, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1, moe_tp_rank=0, share_tp_group=False):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4
    from lmdeploy.pytorch.nn.moe import base as nn_base
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4

    ar_calls = []

    class FakeGroup:

        def __init__(self, has_gpu=True):
            self.gpu_group = object() if has_gpu else None

        def all_reduce_(self, tensor):
            ar_calls.append(tuple(tensor.shape))
            return tensor

    class FakeDistConfig:
        enable_eplb = False

        def __init__(self):
            self.dp = dp
            self.ep = ep
            self.attn_tp = attn_tp
            self.moe_tp = moe_tp

        def get_tp_by_layer(self, layer_type):
            if layer_type == 'moe':
                return moe_tp, TPMode.DEFAULT
            return attn_tp, TPMode.DEFAULT

    dist_config = FakeDistConfig()
    attn_group = FakeGroup(has_gpu=attn_tp > 1)
    moe_group = attn_group if share_tp_group else FakeGroup(has_gpu=moe_tp > 1)
    ctx = SimpleNamespace(
        dist_config=dist_config,
        moe_tp_group=moe_group,
        attn_tp_group=attn_group,
        ep_gpu_group=object() if ep > 1 else None,
    )
    mgr = SimpleNamespace(current_context=lambda: ctx, current_config=lambda: dist_config)
    monkeypatch.setattr(nn_v4, 'get_dist_manager', lambda: mgr)
    monkeypatch.setattr(nn_base, 'get_dist_manager', lambda: mgr)
    monkeypatch.setattr(be_v4, 'get_dist_manager', lambda: mgr)
    monkeypatch.setattr(nn_v4, 'get_ep_world_rank', lambda: (ep, ep_rank))
    monkeypatch.setattr(
        nn_v4,
        'get_tp_world_rank',
        lambda layer='moe': (moe_tp, moe_tp_rank) if layer == 'moe' else (attn_tp, ep_rank),
    )
    return ar_calls


def test_resolve_v41_moe_backend_policy(monkeypatch):
    # Non-CUDA explicit torch.device returns False without probing CUDA.
    assert v41.is_sm90_cuda(torch.device('cpu')) is False
    assert v41.is_sm90_cuda(torch.device('meta')) is False

    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    monkeypatch.setattr(v41, 'is_flashinfer_mxfp4_available', lambda: True)
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: True)

    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=1, attn_tp=4, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'flashinfer_humming'
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=1, dp_size=1, attn_tp=4, moe_tp=4, hidden_dim=5120, ffn_dim=512, enable_deterministic=False
    ) == 'flashinfer_humming'
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'humming'
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=1, attn_tp=4, moe_tp=1, hidden_dim=5120, ffn_dim=192, enable_deterministic=False
    ) == 'triton'

    # enable_deterministic always forces triton.
    for explicit in ('auto', 'flashinfer_humming', 'flashinfer_w4a16', 'humming', 'triton'):
        resolved = v41.resolve_v41_moe_backend(
            explicit, ep_size=4, dp_size=1, attn_tp=4, moe_tp=1,
            hidden_dim=5120, ffn_dim=2304, enable_deterministic=True,
        )
        assert resolved == 'triton'

    # Missing humming falls back to triton on dp > 1 in auto mode.
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: False)
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'triton'

    # Non-SM90 falls back to triton in auto mode.
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: False)
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=1, attn_tp=4, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'triton'

    # Explicit invalid combinations raise.
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    with pytest.raises(ValueError, match='dp==1'):
        v41.resolve_v41_moe_backend(
            'flashinfer_humming', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1,
            hidden_dim=256, ffn_dim=256, enable_deterministic=False,
        )
    with pytest.raises(ValueError, match='divisible by 128'):
        v41.resolve_v41_moe_backend(
            'flashinfer_w4a16', ep_size=1, dp_size=1, attn_tp=1, moe_tp=1,
            hidden_dim=256, ffn_dim=288, enable_deterministic=False,
        )
    with pytest.raises(RuntimeError, match='humming-kernels'):
        v41.resolve_v41_moe_backend(
            'humming', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1,
            hidden_dim=256, ffn_dim=256, enable_deterministic=False,
        )


def test_build_skips_deepep_when_flashinfer_selected(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4

    monkeypatch.setattr(envs, 'v41_moe_backend', 'auto')
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    monkeypatch.setattr(v41, 'is_flashinfer_mxfp4_available', lambda: True)
    monkeypatch.setattr(
        be_v4,
        'TritonFusedMoEV4FP4EPImpl',
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError('DeepEP impl must not be constructed')),
    )
    _patch_dist(monkeypatch, dp=1, ep=4, ep_rank=2, attn_tp=4, moe_tp=1)
    monkeypatch.setattr(be_v4, 'get_build_model_context', lambda: SimpleNamespace(enable_deterministic=False))

    spec = FusedMoEV4FP4BuildSpec(
        top_k=6,
        num_experts=384,
        hidden_dim=5120,
        ffn_dim=2304,
        expert_offset=192,
        swiglu_limit=10.0,
        scale_fmt='ue8m0',
        ep_size=4,
        ep_group=object(),
        num_max_dispatch_tokens_per_rank=1024,
        enable_v41_mxfp4=True,
    )
    impl = be_v4._build_fused_moe_v4_fp4(spec)
    assert isinstance(impl, v41.FlashInferV41MXFP4MoEImpl)
    assert impl.mode == 'flashinfer_humming'
    assert impl.ep_size == 4
    assert impl.ep_rank == 2
    assert impl.num_local_experts == 96
    assert impl.requires_ep_all_reduce is True
    assert impl.prefers_int32_topk_ids is True


def test_v4_fp4_isolation_default_enable_v41_false(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4

    monkeypatch.setattr(envs, 'v41_moe_backend', 'auto')
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    monkeypatch.setattr(v41, 'is_flashinfer_mxfp4_available', lambda: True)
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: True)
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=4, moe_tp=4)
    monkeypatch.setattr(be_v4, 'get_build_model_context', lambda: SimpleNamespace(enable_deterministic=False))

    spec_default = FusedMoEV4FP4BuildSpec(
        top_k=6,
        num_experts=16,
        hidden_dim=5120,
        ffn_dim=512,
        expert_offset=0,
        swiglu_limit=10.0,
        scale_fmt='ue8m0',
        ep_size=1,
        ep_group=None,
        num_max_dispatch_tokens_per_rank=128,
    )
    assert spec_default.enable_v41_mxfp4 is False
    impl_default = be_v4._build_fused_moe_v4_fp4(spec_default)
    assert isinstance(impl_default, be_v4.TritonFusedMoEV4FP4TPImpl)
    assert impl_default.prefers_int32_topk_ids is False

    # Even with explicit env override, non-V4.1 models stay isolated on Triton when enable_v41_mxfp4=False.
    monkeypatch.setattr(envs, 'v41_moe_backend', 'flashinfer_humming')
    impl_still_triton = be_v4._build_fused_moe_v4_fp4(spec_default)
    assert isinstance(impl_still_triton, be_v4.TritonFusedMoEV4FP4TPImpl)


def test_triton_ep_forward_passes_mask_padding(monkeypatch):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.moe import ep_utils
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4

    recorded = []
    for is_decode in (True, False):
        recorded.clear()

        class FakeStepCtx:
            def global_is_decoding(self, _d=is_decode):
                return _d

        class FakeMoE:
            def forward(self, hidden, *args, **kwargs):
                return hidden

        def fake_split(h, w, ids, mask_padding=False):
            recorded.append(mask_padding)
            return h, w, ids, None

        monkeypatch.setattr(model_inputs, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=FakeStepCtx))
        monkeypatch.setattr(ep_utils, 'split_inputs_by_attn_tp', fake_split)
        monkeypatch.setattr(ep_utils, 'gather_outputs_by_attn_tp', lambda out, sz: out)

        impl = be_v4.TritonFusedMoEV4FP4EPImpl.__new__(be_v4.TritonFusedMoEV4FP4EPImpl)
        impl.fusedmoe_build = lambda low_latency_mode=False: FakeMoE()
        x = torch.empty(2, 4)
        out = impl.forward(x, torch.empty(2, 1), torch.zeros(2, 1, dtype=torch.long), None, None, None, None)
        assert out is x
        assert recorded == [is_decode]


def test_autotune_cache_load_and_save_hooks(monkeypatch, tmp_path):
    cache_file = tmp_path / 'fi_cache.json'
    events = []

    class FakeTuner:
        def load_configs(self, path):
            events.append(('load', path))
            return True

        def save_configs(self, path):
            events.append(('save', path))
            with open(path, 'w') as f:
                f.write('{}')

    @contextmanager
    def fake_autotune(tune_mode=True):
        events.append(('ctx', tune_mode))
        yield

    monkeypatch.setattr(v41, '_AUTOTUNE_LOADED_PATHS', set())
    monkeypatch.setattr(v41, '_AUTOTUNED_SHAPES', set())
    monkeypatch.setattr(v41, '_AUTOTUNE_BUCKETS', (1, 4))
    monkeypatch.setattr(v41, '_get_autotuner', lambda: (fake_autotune, FakeTuner()))
    monkeypatch.setattr(envs, 'v41_moe_autotune', True)
    monkeypatch.setattr(envs, 'v41_moe_autotune_cache', str(cache_file))

    v41._maybe_load_autotune_cache()
    assert events == []  # file does not exist yet

    cache_file.write_text('{}')
    v41._maybe_load_autotune_cache()
    v41._maybe_load_autotune_cache()  # idempotent per path
    assert events == [('load', str(cache_file))]

    # Switching to a second distinct cache path in the same process loads it too.
    cache_file_2 = tmp_path / 'fi_cache_2.json'
    cache_file_2.write_text('{}')
    monkeypatch.setattr(envs, 'v41_moe_autotune_cache', str(cache_file_2))
    v41._maybe_load_autotune_cache()
    v41._maybe_load_autotune_cache()
    assert events == [('load', str(cache_file)), ('load', str(cache_file_2))]
    monkeypatch.setattr(envs, 'v41_moe_autotune_cache', str(cache_file))

    if torch.cuda.is_available():
        impl = v41.FlashInferV41MXFP4MoEImpl(
            mode='flashinfer_humming', top_k=2, num_experts=8, num_local_experts=2,
            hidden_dim=128, ffn_dim=128, expert_offset=2, ep_size=4, ep_rank=0, swiglu_limit=10.0,
        )
        fwd_tokens = []
        monkeypatch.setattr(
            impl,
            'forward',
            lambda x, w, ids, *a: fwd_tokens.append((x.size(0), ids.min().item(), ids.max().item())),
        )
        dummy = torch.empty(1, device='cuda')
        impl._maybe_run_autotune(dummy, dummy, dummy, dummy)
        impl._maybe_run_autotune(dummy, dummy, dummy, dummy)  # cached per shape
        assert [t[0] for t in fwd_tokens] == [1, 4]
        assert ('ctx', True) in events
        assert any(e[0] == 'save' for e in events)
        assert (cache_file.stat().st_mode & 0o777) == 0o644


def test_cuda_comm_policy_allows_replicated_tp_ep(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.comm import policy as comm_policy
    from lmdeploy.pytorch.config import DistConfig

    for name in ('enable_flashinfer_allreduce', 'enable_symm_mem_allreduce', 'enable_symm_mem_lmhead'):
        monkeypatch.setattr(comm_policy.envs, name, False)
    for var in ('LMDEPLOY_V41_MOE_BACKEND', 'LMDEPLOY_ENGRAM_PLACEMENT', 'LMDEPLOY_ENGRAM_GPU_PEER'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(comm_policy.envs, 'v41_moe_backend', 'auto', raising=False)
    monkeypatch.setattr(comm_policy.envs, 'engram_placement', 'auto', raising=False)
    monkeypatch.setattr(comm_policy.envs, 'engram_gpu_peer', True, raising=False)

    for tp in (4, 8):
        cfg_default = DistConfig(tp=tp, dp=1, ep=tp)
        assert cfg_default.communication_backend == 'nccl'
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (False, False, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_default, 'default') is False

        # Replicated TP=EP with auto backend does NOT auto-enable SymmetricMemoryAllGather
        # (which regresses non-LM-head TP collectives); FlashInfer/symm flags stay opt-in.
        cfg_auto = DistConfig(tp=tp, dp=1, ep=tp, communication_backend='auto')
        assert comm_policy.get_cuda_communication_policy(cfg_auto, 'tp') == (False, False, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_auto, 'default') is False

        # Pure TP (ep=1) keeps existing auto SymmetricMemoryAllGather behavior.
        cfg_pure_tp_auto = DistConfig(tp=tp, dp=1, ep=1, communication_backend='auto')
        assert comm_policy.get_cuda_communication_policy(cfg_pure_tp_auto, 'tp') == (False, False, True)
        assert comm_policy.requires_cuda_peer_visibility(cfg_pure_tp_auto, 'default') is True

        monkeypatch.setattr(comm_policy.envs, 'enable_flashinfer_allreduce', True)
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (True, False, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_default, 'default') is True
        # enable_deterministic disables non-NCCL CUDA communication providers.
        cfg_det = SimpleNamespace(
            attn_tp=tp, moe_tp=1, dcp=1, dp=1, ep=tp,
            enable_microbatch=False, communication_backend='auto', enable_deterministic=True,
        )
        assert comm_policy.get_cuda_communication_policy(cfg_det, 'tp') is None
        assert comm_policy.requires_cuda_peer_visibility(cfg_det, 'default') is False
        monkeypatch.setattr(comm_policy.envs, 'enable_flashinfer_allreduce', False)

        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_allreduce', True)
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (False, True, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_default, 'default') is True
        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_allreduce', False)

        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_lmhead', True)
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (False, False, True)
        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_lmhead', False)

        cfg_mb = DistConfig(tp=tp, dp=1, ep=tp, enable_microbatch=True, communication_backend='auto')
        assert comm_policy.get_cuda_communication_policy(cfg_mb, 'tp') is None

    dp_ep_cfgs = (
        DistConfig(tp=1, dp=4, ep=4, communication_backend='auto'),
        DistConfig(tp=2, dp=4, ep=8, communication_backend='auto'),
        DistConfig(tp=4, dp=2, ep=8, communication_backend='auto'),
    )
    non_v41_ep_cfg = SimpleNamespace(
        attn_tp=2, dcp=1, dp=1, ep=2, enable_microbatch=False, communication_backend='auto',
    )
    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'flashinfer_humming')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
    for cfg in (*dp_ep_cfgs, non_v41_ep_cfg):
        assert comm_policy.get_cuda_communication_policy(cfg, 'tp') is None
        assert comm_policy.requires_cuda_peer_visibility(cfg, 'default') is False

    # A16: under LMDEPLOY_V41_MOE_BACKEND=auto, DP+EP aligns with SM90 MegaMoE availability while
    # non-V4.1 dp=1 EP stays False identically across CPU and SM90 GPUs.
    if hasattr(comm_policy, '_is_sm90_mega_moe_available'):
        monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'auto')
        for sm90_mega in (False, True):
            monkeypatch.setattr(comm_policy, '_is_sm90_mega_moe_available', lambda _v=sm90_mega: _v)
            for cfg in dp_ep_cfgs:
                assert comm_policy.requires_cuda_peer_visibility(cfg, 'default') is sm90_mega
            assert comm_policy.requires_cuda_peer_visibility(non_v41_ep_cfg, 'default') is False


def test_v41_dp8_mega_moe_peer_visibility_envs_and_agent_gate(monkeypatch):
    import runpy

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.backends.cuda.comm import policy as comm_policy
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod

    # 1. envs.py accepts mega_moe and humming_indexed matching v41_mxfp4._VALID_BACKENDS.
    for val in ('mega_moe', 'humming_indexed'):
        monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', val)
        loaded = runpy.run_path(envs.__file__)
        assert loaded['v41_moe_backend'] == val
    monkeypatch.delenv('LMDEPLOY_V41_MOE_BACKEND', raising=False)

    # 2. policy.requires_cuda_peer_visibility aligns with A16 auto MegaMoE / explicit V4.1 MegaMoE /
    # GPU peer Engram without altering non-MegaMoE/CPU-Engram behavior on CPU or SM90 GPUs.
    dp8 = DistConfig(tp=1, dp=8, ep=8)
    dp8_det = SimpleNamespace(attn_tp=1, moe_tp=1, dcp=1, dp=8, ep=8, world_size=8, enable_deterministic=True)
    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'flashinfer_humming')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
    monkeypatch.delenv('LMDEPLOY_ENGRAM_GPU_PEER', raising=False)
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is False
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'deepgemm_mega_moe') is True

    if hasattr(comm_policy, '_is_sm90_mega_moe_available'):
        monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'auto')
        monkeypatch.setattr(comm_policy, '_is_sm90_mega_moe_available', lambda: False)
        assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is False
        monkeypatch.setattr(comm_policy, '_is_sm90_mega_moe_available', lambda: True)
        assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is True
        assert comm_policy.requires_cuda_peer_visibility(dp8_det, 'default') is False
        monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'flashinfer_humming')

    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'mega_moe')
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is True
    assert comm_policy.requires_cuda_peer_visibility(dp8_det, 'default') is False
    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'flashinfer_humming')

    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'gpu')
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is True
    monkeypatch.setenv('LMDEPLOY_ENGRAM_GPU_PEER', '0')
    assert comm_policy.requires_cuda_peer_visibility(dp8, 'default') is False
    monkeypatch.delenv('LMDEPLOY_ENGRAM_GPU_PEER', raising=False)
    assert comm_policy.requires_cuda_peer_visibility(DistConfig(tp=1, dp=1, ep=1), 'default') is False
    monkeypatch.delenv('LMDEPLOY_ENGRAM_PLACEMENT', raising=False)
    monkeypatch.delenv('LMDEPLOY_V41_MOE_BACKEND', raising=False)

    # 3. BaseModelAgent.build_model admits deepgemm_mega_moe for GLM-5.3 and DeepSeek-V4.1 (raw or VL-wrapped)
    # and still rejects unsupported model_types.
    built_ctxs = []

    def _fake_build_patched(model_config, device=None, build_model_ctx=None):
        built_ctxs.append((model_config.hf_config, build_model_ctx.moe_backend))
        return SimpleNamespace()

    monkeypatch.setattr(agent_mod, 'build_patched_model', _fake_build_patched)
    monkeypatch.setattr(agent_mod, 'get_runai_model_uri', lambda _p: None)
    for hf_cfg, should_pass in (
        (SimpleNamespace(model_type='glm5_next'), True),
        (SimpleNamespace(model_type='deepseek_v41'), True),
        (SimpleNamespace(model_type='deepseek_v41_text'), True),
        (SimpleNamespace(model_type='custom_vl', text_config=SimpleNamespace(model_type='deepseek_v41_text')), True),
        (SimpleNamespace(model_type='llama'), False),
    ):
        fake_agent = SimpleNamespace(
            rank=0,
            need_output=True,
            model_path='/unused',
            adapters=None,
            device='meta',
            strategy_factory=None,
            spec_agent=SimpleNamespace(build_model_context=lambda: None, num_spec_tokens=0),
            model_config=SimpleNamespace(
                enable_replayssm=False,
                custom_module_map=None,
                hf_config=hf_cfg,
                state_cache_is_indexed=False,
                quant_config=None,
                fp32_lm_head=False,
                tie_word_embeddings=False,
                replayssm_buffer_len=0,
            ),
            cache_config=SimpleNamespace(
                kv_transfer_config=None,
                max_batches=16,
                max_prefill_token_num=4096,
            ),
            misc_config=SimpleNamespace(
                enable_return_routed_experts=False,
                language_model_only=True,
                dllm_config=None,
                empty_init=True,
            ),
            backend_config=SimpleNamespace(
                moe_backend='deepgemm_mega_moe',
                enable_deterministic=False,
                model_loader_extra_config=None,
            ),
        )
        if should_pass:
            agent_mod.BaseModelAgent._build_model(fake_agent)
        else:
            with pytest.raises(ValueError, match='SM90 MegaMoE is supported'):
                agent_mod.BaseModelAgent._build_model(fake_agent)
    assert len(built_ctxs) == 4


def test_fused_moe_shared_out_and_all_reduce_override(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4

    for ep, attn_tp, moe_tp, req_ep_ar, share_tp_group, expected_needs in (
        (4, 4, 1, True, False, True),    # TP4+EP4 FlashInfer
        (4, 4, 1, False, False, False),  # TP4+EP4 Triton/DeepEP
        (1, 4, 4, False, False, True),   # TP4+EP1 distinct moe_tp_group -> moe_reduce
        (1, 4, 4, False, True, True),    # TP4+EP1 shared attn_tp_group -> attn_tp_group.all_reduce_
        (4, 1, 1, False, False, False),  # DP4+EP4
        (1, 1, 1, False, False, False),  # TP1
    ):
        dp_val = 1 if ep == attn_tp or ep == 1 else 4
        ar_calls = _patch_dist(
            monkeypatch, dp=dp_val, ep=ep, attn_tp=attn_tp, moe_tp=moe_tp, share_tp_group=share_tp_group,
        )
        moe_red_calls = []

        def fake_moe_reduce(ret, rank, tp_mode, group, _calls=moe_red_calls):
            _calls.append(ret.clone())
            return ret

        monkeypatch.setattr(nn_v4, 'moe_reduce', fake_moe_reduce)

        class FakeImpl:
            requires_ep_all_reduce = req_ep_ar

            def forward(self, x, *a, **kw):
                return torch.full_like(x, 2.0)

        monkeypatch.setattr(nn_v4, 'get_backend', lambda: SimpleNamespace(build_op=lambda spec, **kw: FakeImpl()))
        layer = nn_v4.FusedMoEV4FP4(128, 512, 8, 2, device='cpu')
        assert layer.needs_post_all_reduce is expected_needs

        x = torch.zeros(3, 128, dtype=torch.bfloat16)
        shared = torch.full((3, 128), 5.0, dtype=torch.bfloat16)
        w = torch.ones(3, 2)
        ids = torch.zeros(3, 2, dtype=torch.long)

        out = layer(x, w, ids, shared_out=shared, all_reduce=True)
        assert torch.all(out == 7.0)
        if ep > 1:
            assert len(ar_calls) == (1 if req_ep_ar else 0)
            assert len(moe_red_calls) == 0
        elif share_tp_group and moe_tp > 1:
            assert len(ar_calls) == 1
            assert len(moe_red_calls) == 0
        else:
            assert len(ar_calls) == 0
            assert len(moe_red_calls) == 1
            assert torch.all(moe_red_calls[0] == 7.0)

        ar_calls.clear()
        moe_red_calls.clear()
        out_no_ar = layer(x, w, ids, shared_out=shared, all_reduce=False)
        assert torch.all(out_no_ar == 7.0)
        assert ar_calls == [] and moe_red_calls == []


def test_engram_uses_lmdeploy_dist_and_clears_cuda_last_error(monkeypatch):
    import mmap
    import tempfile

    import lmdeploy.pytorch.distributed as lmd_dist
    from lmdeploy.pytorch.models.deepseek_v41 import engram, engram_loader

    assert engram.dist is lmd_dist

    last_err_calls = []

    class FakeCudart:

        def __init__(self, reg_rc=0, dp_rc=0):
            self.reg_rc = reg_rc
            self.dp_rc = dp_rc
            self.unreg = 0

        def cudaHostRegister(self, ptr, nbytes, flags):
            return self.reg_rc

        def cudaHostGetDevicePointer(self, out_ptr, ptr, flags):
            return self.dp_rc

        def cudaHostUnregister(self, ptr):
            self.unreg += 1
            return 0

        def cudaGetErrorString(self, rc):
            return b'fake error'

        def cudaGetLastError(self):
            last_err_calls.append(1)
            return 0

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip('Requires CUDA SM89+ for UVA registration test')

    for reg_rc, dp_rc, expect_unreg in ((2, 0, 0), (801, 0, 0), (0, 11, 1)):
        last_err_calls.clear()
        fake = FakeCudart(reg_rc=reg_rc, dp_rc=dp_rc)
        monkeypatch.setattr(engram_loader, '_load_cudart', lambda _f=fake: _f)
        with tempfile.TemporaryFile() as tf:
            tf.write(b'\x00' * 4096)
            tf.flush()
            mm = mmap.mmap(tf.fileno(), 4096)
            handle = engram_loader.ShmTableHandle(mm, '/fake', unlinked=True)
            ok, _ = handle.register_uva((16, 256), (16, 8), 0, 4096, device='cuda:0')
            assert ok is False
            assert fake.unreg == expect_unreg
            assert len(last_err_calls) == 1
            handle.close()


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@pytest.mark.parametrize('swiglu_limit', [0.0, 10.0])
@torch.inference_mode()
def test_flashinfer_parity_vs_ref_and_triton(mode, swiglu_limit):
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import TritonFusedMoEV4FP4TPImpl

    num_experts, num_tokens, hidden_dim, ffn_dim, top_k = 4, 16, 256, 256, 2
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    topk_w, topk_ids = torch.softmax(torch.randn(num_tokens, num_experts, device='cuda'), dim=-1).topk(top_k, dim=-1)
    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=1)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=2)

    ref = _ref_moe(x, topk_ids, topk_w, w1_d, w2_d, swiglu_limit=swiglu_limit)
    tri_impl = TritonFusedMoEV4FP4TPImpl(top_k, num_experts, hidden_dim, ffn_dim, 0, swiglu_limit=swiglu_limit)
    tri_out = tri_impl.forward(x, topk_w, topk_ids, w1_i8, s1_e8, w2_i8, s2_e8)

    impl = v41.FlashInferV41MXFP4MoEImpl(
        mode=mode, top_k=top_k, num_experts=num_experts, num_local_experts=num_experts,
        hidden_dim=hidden_dim, ffn_dim=ffn_dim, expert_offset=0, swiglu_limit=swiglu_limit,
    )
    gw, gs, dw, ds = w1_i8.clone(), s1_e8.clone(), w2_i8.clone(), s2_e8.clone()
    gw, gs, dw, ds = impl.update_weights(gw, gs, dw, ds)
    out = impl.forward(x, topk_w, topk_ids, gw, gs, dw, ds)

    tol = 5e-3 if mode == 'flashinfer_humming' else 5e-5
    assert _cos_diff(out, ref) < tol
    assert _cos_diff(out, tri_out) < 5e-3


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@pytest.mark.parametrize('limit', [1.5, 10.0])
@torch.inference_mode()
def test_flashinfer_asymmetric_swiglu_limit(mode, limit):
    hidden_dim, ffn_dim = 128, 128
    codes1 = torch.zeros((1, 2 * ffn_dim, hidden_dim), dtype=torch.uint8, device='cuda')
    s1 = torch.full((1, 2 * ffn_dim, hidden_dim // 32), 127, dtype=torch.uint8, device='cuda')
    s1[0, :4, 0] = 129  # 4.0
    s1[0, ffn_dim:ffn_dim + 4, 0] = 129
    # gate: [-24, +24, +24, -2], up: [+4, +24, -24, -24]
    codes1[0, 0, 0], codes1[0, 1, 0], codes1[0, 2, 0], codes1[0, 3, 0] = 15, 7, 7, 9
    codes1[0, ffn_dim:ffn_dim + 4, 0] = torch.tensor([2, 7, 15, 15], dtype=torch.uint8, device='cuda')
    w1_i8 = (codes1[..., 0::2] | (codes1[..., 1::2] << 4)).view(torch.int8).contiguous()
    s1_e8 = s1.view(torch.float8_e8m0fnu).contiguous()

    codes2 = torch.zeros((1, hidden_dim, ffn_dim), dtype=torch.uint8, device='cuda')
    s2 = torch.full((1, hidden_dim, ffn_dim // 32), 127, dtype=torch.uint8, device='cuda')
    for r in range(4):
        codes2[0, r, r] = 2  # 1.0
    w2_i8 = (codes2[..., 0::2] | (codes2[..., 1::2] << 4)).view(torch.int8).contiguous()
    s2_e8 = s2.view(torch.float8_e8m0fnu).contiguous()

    w1_d = _FP4_TABLE.cuda()[codes1.long()] * s1_e8.float().repeat_interleave(32, -1)
    w2_d = _FP4_TABLE.cuda()[codes2.long()] * s2_e8.float().repeat_interleave(32, -1)
    x = torch.zeros((1, hidden_dim), dtype=torch.bfloat16, device='cuda')
    x[0, 0] = 1.0
    ids = torch.zeros((1, 1), dtype=torch.long, device='cuda')
    ws = torch.ones((1, 1), dtype=torch.float32, device='cuda')
    ref = _ref_moe(x, ids, ws, w1_d, w2_d, swiglu_limit=limit)[0, :4]

    impl = v41.FlashInferV41MXFP4MoEImpl(
        mode=mode, top_k=1, num_experts=1, num_local_experts=1,
        hidden_dim=hidden_dim, ffn_dim=ffn_dim, expert_offset=0, swiglu_limit=limit,
    )
    gw, gs, dw, ds = impl.update_weights(w1_i8.clone(), s1_e8.clone(), w2_i8.clone(), s2_e8.clone())
    out = impl.forward(x, ws, ids, gw, gs, dw, ds)[0, :4].float()
    assert torch.allclose(out, ref, rtol=0.05 if mode == 'flashinfer_humming' else 0.02, atol=0.1)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_ep_slicing_and_padding(mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    ar_calls = _patch_dist(monkeypatch, dp=1, ep=4, ep_rank=1, attn_tp=4, moe_tp=1)

    num_experts, ep_rank = 16, 1
    num_local, hidden_dim, ffn_dim, top_k, num_tokens = 4, 256, 256, 2, 12
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert isinstance(layer.impl, v41.FlashInferV41MXFP4MoEImpl)

    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, seed=11)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, seed=12)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()

    torch.manual_seed(7)
    x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.randn(num_tokens, num_experts, device='cuda').topk(top_k, dim=-1).indices
    ids[0, :] = -1  # padded route
    ws = torch.rand(num_tokens, top_k, dtype=torch.float32, device='cuda')
    ref = _ref_moe(x, ids, ws, w1_d, w2_d, swiglu_limit=10.0, expert_offset=ep_rank * num_local)

    out = layer(x, ws, ids)
    assert ar_calls == [(num_tokens, hidden_dim)]
    assert torch.isfinite(out).all()
    assert out[0].abs().max().item() == 0.0
    tol = 5e-3 if mode == 'flashinfer_humming' else 5e-5
    assert _cos_diff(out, ref) < tol

    # All-miss routing (unique expert IDs strictly outside [4, 8)) must return exact zeros.
    miss_ids = torch.arange(top_k, dtype=torch.long, device='cuda').unsqueeze(0).expand(num_tokens, -1).contiguous()
    miss_out = layer(x, ws, miss_ids)
    assert miss_out.abs().max().item() == 0.0

    # Zero-token forward.
    empty = layer(x[:0], ws[:0], ids[:0])
    assert empty.shape == (0, hidden_dim)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('ffn_dim,tp,tp_rank,expected_local', [(2048, 4, 2, 512), (2304, 8, 0, 384), (2304, 8, 7, 256)])
@torch.inference_mode()
def test_flashinfer_tp_ep1_shapes(ffn_dim, tp, tp_rank, expected_local, monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', 'flashinfer_w4a16')
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=tp, moe_tp=tp, moe_tp_rank=tp_rank)
    monkeypatch.setattr(nn_v4, 'moe_reduce', lambda ret, **kw: ret)

    num_experts, hidden_dim, top_k = 2, 256, 1
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert layer.impl.ffn_dim == expected_local
    assert layer.impl.ep_size == 1

    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=21)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=22)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()

    splits = layer.gate_up.ffn_split_sizes
    start = sum(splits[:tp_rank])
    end = start + splits[tp_rank]
    w1_local_d = torch.cat([w1_d[:, start:end], w1_d[:, ffn_dim + start:ffn_dim + end]], dim=1)
    w2_local_d = w2_d[:, :, start:end]

    x = torch.randn(4, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.zeros((4, 1), dtype=torch.long, device='cuda')
    ws = torch.ones((4, 1), dtype=torch.float32, device='cuda')
    out = layer(x, ws, ids)
    ref = _ref_moe(x, ids, ws, w1_local_d, w2_local_d, swiglu_limit=10.0)
    assert _cos_diff(out, ref) < 1e-4


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_update_idempotent_reload_sleep_and_vram(mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    _patch_dist(monkeypatch, dp=1, ep=1, attn_tp=1, moe_tp=1)

    num_experts, hidden_dim, ffn_dim, top_k = 4, 256, 256, 2
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=31)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=32)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)

    ptr_w1 = layer.gate_up.weight.data_ptr()
    ptr_s1 = layer.gate_up.scale.data_ptr()
    layer.update_weights()
    assert layer.gate_up.weight.data_ptr() == ptr_w1
    assert layer.gate_up.scale.data_ptr() == ptr_s1

    x = torch.randn(8, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.randn(8, num_experts, device='cuda').topk(top_k, dim=-1).indices
    ws = torch.ones((8, top_k), dtype=torch.float32, device='cuda') * 0.5
    out1 = layer(x, ws, ids)

    # Calling update_weights() again without reload must be a safe no-op.
    layer.update_weights()
    out2 = layer(x, ws, ids)
    assert torch.equal(out1, out2)

    # sleep(1) offloads to CPU and releases transient GPU buffers; wakeup restores exact output.
    layer.to('cpu')
    assert layer.impl._swiglu_limit_buf is None
    assert layer.impl._reserved_one is None
    if mode == 'flashinfer_humming':
        assert layer.impl._r1_scaled.device.type == 'cpu'
        assert layer.impl._r2_scaled.device.type == 'cpu'
    layer.to('cuda')
    assert layer.impl._swiglu_limit_buf is not None and layer.impl._swiglu_limit_buf.is_cuda
    assert torch.equal(out1, layer(x, ws, ids))

    # RL reload: update gate_up only and verify down is preserved while gate_up is re-repacked.
    nw1_d, nw1_i8, ns1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=33)
    half = ffn_dim
    for e in range(num_experts):
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[e, :half], expert_id=e, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[e, half:], expert_id=e, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[e, :half], expert_id=e, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[e, half:], expert_id=e, shard_id='up')
    layer.update_weights()
    out_new = layer(x, ws, ids)
    ref_new = _ref_moe(x, ids, ws, nw1_d, w2_d, swiglu_limit=10.0)
    assert not torch.equal(out_new, out1)
    assert _cos_diff(out_new, ref_new) < (5e-3 if mode == 'flashinfer_humming' else 5e-5)

    # sleep(2) -> meta drops residuals and resets repacked flags.
    layer.to('meta')
    assert layer.impl._r1_scaled is None and layer.impl._r2_scaled is None
    assert layer.impl._gate_up_repacked is False and layer.impl._down_repacked is False
    assert layer.gate_up._repacked is False and layer.down._repacked is False

    # Deferred update_weights() on CPU then .to('cuda').
    cpu_layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cpu', enable_v41_mxfp4=True,
    )
    _load_layer_weights(cpu_layer, w1_i8.cpu(), s1_e8.cpu(), w2_i8.cpu(), s2_e8.cpu())
    cpu_layer.update_weights()
    assert cpu_layer.impl._needs_repack is True
    cpu_layer.to('cuda')
    assert cpu_layer.impl._repacked is True
    assert torch.equal(out1, cpu_layer(x, ws, ids))


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_repack_does_not_double_vram(mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    _patch_dist(monkeypatch, dp=1, ep=4, ep_rank=0, attn_tp=4, moe_tp=1)

    # 64 local experts, H=2048, I=1024 -> ~200 MiB gate_up + 100 MiB down = ~318 MiB total.
    num_local, hidden_dim, ffn_dim = 64, 2048, 1024
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_local * 4, 2, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    layer.gate_up.weight.data.zero_()
    layer.gate_up.scale.data.view(torch.uint8).fill_(127)
    layer.down.weight.data.zero_()
    layer.down.scale.data.view(torch.uint8).fill_(127)
    weight_bytes = (
        layer.gate_up.weight.nbytes + layer.gate_up.scale.nbytes + layer.down.weight.nbytes + layer.down.scale.nbytes
    )

    # Warmup module import/JIT before measuring memory.
    layer.impl._ensure_runtime()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    layer.update_weights()
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()

    assert after - before <= 4 * 1024 * 1024, f'Permanent VRAM grew by {(after - before) / 1e6:.2f} MB'
    assert peak - before < 0.75 * weight_bytes, (
        f'Transient peak {(peak - before) / 1e6:.1f} MB exceeded 0.75x weight_bytes ({weight_bytes / 1e6:.1f} MB)'
    )


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_cuda_graph_zero_sync(mode):
    num_local, hidden_dim, ffn_dim, top_k, num_tokens = 4, 256, 256, 2, 8
    _, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, seed=41, need_dense=False)
    _, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, seed=42, need_dense=False)
    impl = v41.FlashInferV41MXFP4MoEImpl(
        mode=mode, top_k=top_k, num_experts=16, num_local_experts=num_local,
        hidden_dim=hidden_dim, ffn_dim=ffn_dim, expert_offset=4, ep_size=4, ep_rank=1, swiglu_limit=10.0,
    )
    gw, gs, dw, ds = impl.update_weights(w1_i8, s1_e8, w2_i8, s2_e8)

    x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.randn(num_tokens, 16, device='cuda').topk(top_k, dim=-1).indices.to(torch.int32)
    ids[0, 0] = -1
    ws = torch.rand(num_tokens, top_k, dtype=torch.float32, device='cuda')

    eager = impl.forward(x, ws, ids, gw, gs, dw, ds)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        impl.forward(x, ws, ids, gw, gs, dw, ds)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            torch.cuda.set_sync_debug_mode('error')
            captured = impl.forward(x, ws, ids, gw, gs, dw, ds)
            torch.cuda.set_sync_debug_mode(0)
        captured.zero_()
        torch.cuda.set_sync_debug_mode('error')
        graph.replay()
        torch.cuda.set_sync_debug_mode(0)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_HUMMING), reason='Requires SM90 CUDA + humming-kernels')
@torch.inference_mode()
def test_humming_standalone_ep_contiguous_masked_and_lifecycle(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import TritonFusedMoEV4FP4EPImpl
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    num_local, hidden_dim, ffn_dim, limit = 4, 256, 256, 10.0
    # Wide E8M0 range [-16, -1] exercises auto channel weight_scale_2.
    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, exp_min=-16, exp_max=-1, seed=51)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, exp_min=-16, exp_max=-1, seed=52)

    state = v41.HummingV41EPGemmState(num_local, hidden_dim, ffn_dim, act_group_size=128)
    _patch_dist(monkeypatch, dp=4, ep=4, ep_rank=0, attn_tp=1, moe_tp=1)
    impl = TritonFusedMoEV4FP4EPImpl.__new__(TritonFusedMoEV4FP4EPImpl)
    impl._humming = state
    impl.act_group_size = 128

    monkeypatch.setattr(
        'lmdeploy.pytorch.nn.moe.v4_fp4.get_backend',
        lambda: SimpleNamespace(build_op=lambda spec, **kw: impl),
    )
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_local * 4, 2, swiglu_limit=limit, device='cuda', enable_v41_mxfp4=True,
    )
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()
    assert state._repacked is True

    # Contiguous (includes 0-token expert 1; accepts both Tensor and list[int] counts).
    counts = torch.tensor([5, 0, 7, 3], dtype=torch.int64, device='cuda')
    total = int(counts.sum().item())
    rx = torch.randn(total, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    out_c = state.forward_contiguous(
        rx, counts, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    out_c_list = state.forward_contiguous(
        rx, [5, 0, 7, 3], layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    assert torch.equal(out_c, out_c_list)
    ref_c = torch.empty((total, hidden_dim), dtype=torch.float32, device='cuda')
    pos = 0
    for e in range(num_local):
        c = int(counts[e].item())
        if c > 0:
            gu = rx[pos:pos + c].float() @ w1_d[e].T
            g, u = gu.chunk(2, dim=-1)
            ref_c[pos:pos + c] = (F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)) @ w2_d[e].T
            pos += c
    assert _cos_diff(out_c, ref_c) < 5e-3

    # End-to-end V4FP4FusedMoENormal with HummingV41EPGemmState (unpermuted dispatch + list[int] counts + multi-local).
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import V4FP4FusedMoENormal

    rx_n = torch.randn(6, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    recv_ids = torch.tensor(
        [[0, 2], [-1, 3], [0, -1], [-1, -1], [2, 3], [0, 3]],
        dtype=torch.int64,
        device='cuda',
    )
    recv_w = torch.tensor(
        [[0.6, 0.4], [0.0, 0.8], [0.5, 0.0], [0.0, 0.0], [0.3, 0.7], [0.45, 0.55]],
        dtype=torch.float32,
        device='cuda',
    )
    list_counts = [3, 0, 2, 3]  # expert 1 empty

    class FakeDispatcherNormal:
        def dispatch(self, x, ids, ws, expert_list=None):
            return rx_n, recv_ids, recv_w, list_counts

        def combine(self, out):
            return out

    moe_normal = V4FP4FusedMoENormal.__new__(V4FP4FusedMoENormal)
    moe_normal.num_experts = num_local * 4
    moe_normal.num_local_experts = num_local
    moe_normal.top_k = 2
    moe_normal.swiglu_limit = limit
    moe_normal.scale_fmt = 'ue8m0'
    moe_normal.hidden_dim = hidden_dim
    moe_normal.ffn_dim = ffn_dim
    moe_normal.out_dtype = torch.bfloat16
    moe_normal.act_group_size = 128
    moe_normal.humming_state = state
    moe_normal.token_dispatcher = FakeDispatcherNormal()

    out_normal = moe_normal.forward(
        rx_n, recv_w, recv_ids, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
    )
    ref_normal = _ref_moe(rx_n, recv_ids, recv_w, w1_d, w2_d, swiglu_limit=limit)
    assert out_normal[3].abs().max().item() == 0.0
    assert _cos_diff(out_normal, ref_normal) < 5e-3

    # Idempotent second update_weights().
    layer.update_weights()
    assert torch.equal(
        out_c,
        state.forward_contiguous(
            rx, counts, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
            swiglu_limit=limit, group_size=128,
        ),
    )

    # Zero-token contiguous.
    assert state.forward_contiguous(
        rx[:0], torch.zeros_like(counts), layer.gate_up.weight, layer.gate_up.scale,
        layer.down.weight, layer.down.scale,
    ).shape == (0, hidden_dim)

    # Masked (includes 0-token expert 1).
    max_m = 12
    rx_m = torch.randn(num_local, max_m, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    masked_m = counts.to(torch.int32)
    aq, a_s = quant_fp8(rx_m.view(-1, hidden_dim), 128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
    out_m = state.forward_masked(
        (aq.view(num_local, max_m, hidden_dim), a_s.view(num_local, max_m, hidden_dim // 128)),
        masked_m, 4, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    ref_parts, out_parts = [], []
    for e in range(num_local):
        c = int(counts[e].item())
        if c > 0:
            gu = rx_m[e, :c].float() @ w1_d[e].T
            g, u = gu.chunk(2, dim=-1)
            ref_parts.append((F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)) @ w2_d[e].T)
            out_parts.append(out_m[e, :c])
    assert _cos_diff(torch.cat(out_parts), torch.cat(ref_parts)) < 5e-3

    # sleep(1) -> wakeup.
    layer.to('cpu')
    assert state._locks is None
    layer.to('cuda')
    assert state._locks is not None and state._locks.is_cuda

    # Partial single-expert reload on standalone Humming (which reshapes the whole tensor) must fail loudly.
    half = ffn_dim
    layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[0, :half], expert_id=0, shard_id='gate')
    layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[0, half:], expert_id=0, shard_id='up')
    layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[0, :half], expert_id=0, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[0, half:], expert_id=0, shard_id='up')
    with pytest.raises(RuntimeError, match='reload all local experts'):
        layer.update_weights()

    # Full RL reload restores canonical shape cleanly after humming layout transform.
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    assert tuple(layer.gate_up.weight.shape) == (num_local, 2 * ffn_dim, hidden_dim // 2)
    assert tuple(layer.gate_up.scale.shape) == (num_local, 2 * ffn_dim, hidden_dim // 32)
    layer.update_weights()
    assert state._repacked is True

    # R04: sleep(1) -> CPU single-pair reload (gate_up only, down stays packed) -> wakeup to CUDA.
    nw1_d, nw1_i8, ns1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, exp_min=-16, exp_max=-1, seed=53)
    layer.to('cpu')
    down_shape_before = tuple(layer.down.weight.shape)
    for le in range(num_local):
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[le, :half].cpu(), expert_id=le, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[le, half:].cpu(), expert_id=le, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[le, :half].cpu(), expert_id=le, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[le, half:].cpu(), expert_id=le, shard_id='up')
    layer.update_weights()
    assert state._needs_repack is True
    assert state._gate_up_repacked is False and layer.gate_up._repacked is False
    assert state._down_repacked is True and layer.down._repacked is True
    assert tuple(layer.down.weight.shape) == down_shape_before
    layer.to('cuda')
    assert state._repacked is True and state._needs_repack is False
    out_c_after = state.forward_contiguous(
        rx, counts, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    ref_c_after = torch.empty((total, hidden_dim), dtype=torch.float32, device='cuda')
    pos = 0
    for e in range(num_local):
        c = int(counts[e].item())
        if c > 0:
            gu = rx[pos:pos + c].float() @ nw1_d[e].T
            g, u = gu.chunk(2, dim=-1)
            ref_c_after[pos:pos + c] = (F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)) @ w2_d[e].T
            pos += c
    assert not torch.equal(out_c_after, out_c)
    assert _cos_diff(out_c_after, ref_c_after) < 5e-3


def test_humming_cpu_deferred_single_pair_reload_preserves_other_pair(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import TritonFusedMoEV4FP4EPImpl
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    num_local, hidden_dim, ffn_dim = 2, 128, 128
    state = v41.HummingV41EPGemmState(num_local, hidden_dim, ffn_dim, act_group_size=128)
    _patch_dist(monkeypatch, dp=2, ep=2, ep_rank=0, attn_tp=1, moe_tp=1)
    impl = TritonFusedMoEV4FP4EPImpl.__new__(TritonFusedMoEV4FP4EPImpl)
    impl._humming = state
    impl.act_group_size = 128

    monkeypatch.setattr(
        'lmdeploy.pytorch.nn.moe.v4_fp4.get_backend',
        lambda: SimpleNamespace(build_op=lambda spec, **kw: impl),
    )
    layer = FusedMoEV4FP4(hidden_dim, ffn_dim, num_local * 2, 2, device='cpu', enable_v41_mxfp4=True)

    # Simulate already-transformed Humming weights on both gate_up and down, now offloaded to CPU.
    packed_gu_w = torch.zeros((num_local, 32, 32), dtype=torch.int32)
    packed_gu_s = torch.zeros((num_local, 32, 4), dtype=torch.int32)
    packed_d_w = torch.full((num_local, 16, 32), 42, dtype=torch.int32)
    packed_d_s = torch.full((num_local, 16, 4), 17, dtype=torch.int32)
    state._gate_up_repacked = True
    state._down_repacked = True
    layer.gate_up.update(packed_gu_w, packed_gu_s, repacked=True)
    layer.down.update(packed_d_w, packed_d_s, repacked=True)

    # Reload ALL local experts of gate_up ONLY while on CPU (down remains packed).
    w1 = torch.zeros((num_local, 2 * ffn_dim, hidden_dim // 2), dtype=torch.int8)
    s1 = torch.full((num_local, 2 * ffn_dim, hidden_dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    for le in range(num_local):
        layer.gate_up.weight_loader(layer.gate_up.weight, w1[le, :ffn_dim], expert_id=le, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, w1[le, ffn_dim:], expert_id=le, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1[le, :ffn_dim], expert_id=le, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1[le, ffn_dim:], expert_id=le, shard_id='up')

    layer.update_weights()
    assert state._needs_repack is True
    assert impl._gate_up_repacked is False and layer.gate_up._repacked is False
    assert impl._down_repacked is True and layer.down._repacked is True
    assert tuple(layer.down.weight.shape) == (num_local, 16, 32)

    # Simulate wakeup on CUDA: only gate_up is transformed; already-packed down must NOT be re-transformed.
    transformed_pairs = []

    def fake_transform_pair(w, s, rows, cols):
        transformed_pairs.append((rows, cols))
        return (
            'cfg',
            torch.zeros((num_local, 32, 32), dtype=torch.int32),
            torch.zeros((num_local, 32, 4), dtype=torch.int32),
            None,
        )

    def fake_cuda_update(gw, gs, dw, ds):
        if not state._gate_up_repacked:
            _, gw, gs, _ = fake_transform_pair(gw, gs, 2 * ffn_dim, hidden_dim)
            state._gate_up_repacked = True
        if not state._down_repacked:
            _, dw, ds, _ = fake_transform_pair(dw, ds, hidden_dim, ffn_dim)
            state._down_repacked = True
        state._needs_repack = False
        return gw, gs, dw, ds

    monkeypatch.setattr(state, 'update_weights', fake_cuda_update)
    assert layer.gate_up.weight.shape == (num_local, 2 * ffn_dim, hidden_dim // 2)
    layer.update_weights()
    assert transformed_pairs == [(2 * ffn_dim, hidden_dim)]
    assert state._repacked is True and state._needs_repack is False
    assert layer.gate_up._repacked is True and layer.down._repacked is True
    assert torch.equal(layer.down.weight, packed_d_w)
    assert torch.equal(layer.down.scale, packed_d_s)


def test_cu13_nvrtc_cdll_preload_suppresses_warning(monkeypatch, tmp_path, caplog):
    import ctypes
    import importlib
    import logging

    lib_dir = tmp_path / 'lib'
    inc_dir = tmp_path / 'include'
    lib_dir.mkdir()
    inc_dir.mkdir()
    builtins_so = lib_dir / 'libnvrtc-builtins.so.13.0'
    builtins_alt = lib_dir / 'libnvrtc-builtins.alt.so.13.0'
    nvrtc_so = lib_dir / 'libnvrtc.so.13'
    builtins_so.write_bytes(b'')
    builtins_alt.write_bytes(b'')
    nvrtc_so.write_bytes(b'')

    fake_cu13 = SimpleNamespace(__path__=[str(tmp_path)])
    loaded = []

    def fake_cdll(path, mode=0):
        loaded.append((path, mode))
        return object()

    orig_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        'import_module',
        lambda name, *a, **kw: fake_cu13 if name == 'nvidia.cu13' else orig_import(name, *a, **kw),
    )
    monkeypatch.setattr(v41, '_CU13_ENV_CONFIGURED', False)
    monkeypatch.setattr(v41, '_PRELOADED_LIBS', [])
    monkeypatch.setattr(v41, '_has_linker_libnvrtc', lambda: True)
    monkeypatch.setattr(ctypes, 'CDLL', fake_cdll)
    monkeypatch.delenv('LD_LIBRARY_PATH', raising=False)

    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        v41._ensure_cu13_jit_env()

    assert loaded == [(str(builtins_so), ctypes.RTLD_GLOBAL), (str(nvrtc_so), ctypes.RTLD_GLOBAL)]
    assert not any('LD_LIBRARY_PATH' in rec.getMessage() for rec in caplog.records)

    # When CDLL preload fails and LD_LIBRARY_PATH lacks lib_dir, emit the warning.
    def fail_cdll(path, mode=0):
        raise OSError('cannot open')

    caplog.clear()
    monkeypatch.setattr(v41, '_CU13_ENV_CONFIGURED', False)
    monkeypatch.setattr(v41, '_PRELOADED_LIBS', [])
    monkeypatch.setattr(ctypes, 'CDLL', fail_cdll)
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        v41._ensure_cu13_jit_env()
    assert any('LD_LIBRARY_PATH' in rec.getMessage() for rec in caplog.records)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
def test_cu13_nvrtc_zero_config_subprocess():
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    code = (
        'import torch\n'
        'from lmdeploy.pytorch.backends.cuda.moe import v41_mxfp4 as v41\n'
        'assert v41.is_flashinfer_mxfp4_available(), "flashinfer not available"\n'
        'impl = v41.FlashInferV41MXFP4MoEImpl(\n'
        '    mode="flashinfer_w4a16", top_k=1, num_experts=2, num_local_experts=2,\n'
        '    hidden_dim=128, ffn_dim=128, expert_offset=0, swiglu_limit=10.0,\n'
        ')\n'
        'w1 = torch.zeros((2, 256, 64), dtype=torch.int8, device="cuda")\n'
        's1 = torch.full((2, 256, 4), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)\n'
        'w2 = torch.zeros((2, 128, 64), dtype=torch.int8, device="cuda")\n'
        's2 = torch.full((2, 128, 4), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)\n'
        'gw, gs, dw, ds = impl.update_weights(w1, s1, w2, s2)\n'
        'x = torch.zeros((2, 128), dtype=torch.bfloat16, device="cuda")\n'
        'ids = torch.zeros((2, 1), dtype=torch.int32, device="cuda")\n'
        'ws = torch.ones((2, 1), dtype=torch.float32, device="cuda")\n'
        'out = impl.forward(x, ws, ids, gw, gs, dw, ds)\n'
        'assert out.shape == (2, 128) and torch.isfinite(out).all()\n'
        'print("ZERO_CONFIG_NVRTC_OK")\n'
    )
    proc = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f'stdout={proc.stdout}\nstderr={proc.stderr}'
    assert 'ZERO_CONFIG_NVRTC_OK' in proc.stdout
    assert 'not in LD_LIBRARY_PATH' not in proc.stderr


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@pytest.mark.parametrize('ep_mode', [False, True])
@torch.inference_mode()
def test_flashinfer_partial_expert_reload_and_incomplete_guards(mode, ep_mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    if ep_mode:
        ep_size, ep_rank, num_experts, num_local = 4, 1, 16, 4
        _patch_dist(monkeypatch, dp=1, ep=ep_size, ep_rank=ep_rank, attn_tp=ep_size, moe_tp=1)
    else:
        ep_size, ep_rank, num_experts, num_local = 1, 0, 4, 4
        _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1)

    hidden_dim, ffn_dim, top_k = 256, 256, 2
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert isinstance(layer.impl, v41.FlashInferV41MXFP4MoEImpl)

    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, seed=61)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, seed=62)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()

    offset = layer.expert_offset
    torch.manual_seed(63)
    x = torch.randn(10, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.tensor(
        [[offset + (t % num_local), offset + ((t + 1) % num_local)] for t in range(10)],
        dtype=torch.long,
        device='cuda',
    )
    ws = torch.full((10, top_k), 0.5, dtype=torch.float32, device='cuda')
    tol = 5e-3 if mode == 'flashinfer_humming' else 5e-5

    out0 = layer(x, ws, ids)
    ref0 = _ref_moe(x, ids, ws, w1_d, w2_d, swiglu_limit=10.0, expert_offset=offset)
    assert _cos_diff(out0, ref0) < tol

    # Snapshot repacked weights/scales before single-expert gate_up reload.
    gu_w_snap = layer.gate_up.weight.detach().clone()
    gu_s_snap = layer.gate_up.scale.detach().view(torch.uint8).clone()
    d_w_snap = layer.down.weight.detach().clone()
    d_s_snap = layer.down.scale.detach().view(torch.uint8).clone()

    # Reload ONLY local expert 1 in gate_up (complete: gate+up weights & scales).
    nw1_d, nw1_i8, ns1_e8 = _make_mxfp4(1, 2 * ffn_dim, hidden_dim, seed=64)
    half = ffn_dim
    ge1 = offset + 1
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, half:], expert_id=ge1, shard_id='up')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, half:], expert_id=ge1, shard_id='up')

    # Calling forward() before update_weights() must raise loudly.
    with pytest.raises(RuntimeError, match='update_weights'):
        layer(x, ws, ids)

    layer.update_weights()
    for untouched in (0, 2, 3):
        assert torch.equal(layer.gate_up.weight[untouched], gu_w_snap[untouched])
        assert torch.equal(layer.gate_up.scale.view(torch.uint8)[untouched], gu_s_snap[untouched])
    assert torch.equal(layer.down.weight, d_w_snap)
    assert torch.equal(layer.down.scale.view(torch.uint8), d_s_snap)

    w1_d_updated = w1_d.clone()
    w1_d_updated[1] = nw1_d[0]
    out1 = layer(x, ws, ids)
    ref1 = _ref_moe(x, ids, ws, w1_d_updated, w2_d, swiglu_limit=10.0, expert_offset=offset)
    assert not torch.equal(out1, out0)
    assert _cos_diff(out1, ref1) < tol

    # Reload ONLY local expert 2 in down (complete: weight & scale).
    d_w_snap2 = layer.down.weight.detach().clone()
    d_s_snap2 = layer.down.scale.detach().view(torch.uint8).clone()
    nw2_d, nw2_i8, ns2_e8 = _make_mxfp4(1, hidden_dim, ffn_dim, seed=65)
    ge2 = offset + 2
    layer.down.weight_loader(layer.down.weight, nw2_i8[0], expert_id=ge2, shard_id='down')
    layer.down.scale_loader(layer.down.scale, ns2_e8[0], expert_id=ge2, shard_id='down')
    with pytest.raises(RuntimeError, match='update_weights'):
        layer(x, ws, ids)
    layer.update_weights()
    for untouched in (0, 1, 3):
        assert torch.equal(layer.down.weight[untouched], d_w_snap2[untouched])
        assert torch.equal(layer.down.scale.view(torch.uint8)[untouched], d_s_snap2[untouched])

    w2_d_updated = w2_d.clone()
    w2_d_updated[2] = nw2_d[0]
    out2 = layer(x, ws, ids)
    ref2 = _ref_moe(x, ids, ws, w1_d_updated, w2_d_updated, swiglu_limit=10.0, expert_offset=offset)
    assert not torch.equal(out2, out1)
    assert _cos_diff(out2, ref2) < tol

    # Incomplete reload guards:
    # 1) gate_up weight-only (missing scale).
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, half:], expert_id=ge1, shard_id='up')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.gate_up.clear_dirty()

    # 2) gate_up scale-only (missing weight).
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, half:], expert_id=ge1, shard_id='up')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.gate_up.clear_dirty()

    # 3) gate_up gate-only (missing up).
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, :half], expert_id=ge1, shard_id='gate')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.gate_up.clear_dirty()

    # 4) down weight-only (missing scale).
    layer.down.weight_loader(layer.down.weight, nw2_i8[0], expert_id=ge2, shard_id='down')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.down.clear_dirty()

    # 5) down scale-only (missing weight).
    layer.down.scale_loader(layer.down.scale, ns2_e8[0], expert_id=ge2, shard_id='down')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.down.clear_dirty()


def test_v41_tp_n128_policy_and_padded_tp_weights_cpu(monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import V4ExpertTPWeights

    assert v41.resolve_v41_tp_pad_ffn_dim(2304, 8) == (288, 320)
    assert v41.resolve_v41_tp_pad_ffn_dim(2304, 4) == (576, 576)
    assert v41.resolve_v41_tp_pad_ffn_dim(2304, 2) == (1152, 1152)
    assert v41.resolve_v41_tp_pad_ffn_dim(2304, 1) is None

    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: True)
    assert v41.should_use_v41_humming_indexed(
        'auto', ep_size=1, tp=8, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == (True, 288, 320)
    assert v41.should_use_v41_humming_indexed(
        'auto', ep_size=1, tp=4, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == (True, 576, 576)
    # Uniformly 128-aligned TP2 stays on auto non-padded path; deterministic & EP>1 always False.
    assert v41.should_use_v41_humming_indexed(
        'auto', ep_size=1, tp=2, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == (False, None, None)
    assert v41.should_use_v41_humming_indexed(
        'auto', ep_size=1, tp=8, hidden_dim=5120, ffn_dim=2304, enable_deterministic=True
    ) == (False, None, None)
    assert v41.should_use_v41_humming_indexed(
        'auto', ep_size=8, tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == (False, None, None)

    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: False)
    assert v41.should_use_v41_humming_indexed(
        'auto', ep_size=1, tp=8, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == (False, None, None)
    with pytest.raises(RuntimeError, match='humming-kernels'):
        v41.should_use_v41_humming_indexed(
            'humming_indexed', ep_size=1, tp=8, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
        )

    # Verify V4ExpertTPWeights uniform_pad_align=64 sharding and active tail zeroing (meta->to_empty safety).
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=8, moe_tp=8, moe_tp_rank=3)
    gu = V4ExpertTPWeights(2, 512, 2304, weight_type='gate_up', device=torch.device('cpu'), uniform_pad_align=64)
    dn = V4ExpertTPWeights(2, 512, 2304, weight_type='down', device=torch.device('cpu'), uniform_pad_align=64)
    assert gu.valid_local_ffn_dim == 288 and gu.local_ffn_dim == 320 and gu._is_padded is True
    assert gu.weight.shape == (2, 640, 256) and gu.scale.shape == (2, 640, 16)
    assert dn.weight.shape == (2, 512, 160) and dn.scale.shape == (2, 512, 10)

    # Pre-fill with 0xFF (simulating uninitialized to_empty memory) and verify loaders zero all padding tails.
    gu.weight.data.fill_(-1)
    gu.scale.data.view(torch.uint8).fill_(0xFF)
    dn.weight.data.fill_(-1)
    dn.scale.data.view(torch.uint8).fill_(0xFF)

    _, w1_full, s1_full = _make_mxfp4(1, 2 * 2304, 512, device='cpu', seed=71, need_dense=False)
    _, w2_full, s2_full = _make_mxfp4(1, 512, 2304, device='cpu', seed=72, need_dense=False)
    gu.weight_loader(gu.weight, w1_full[0, :2304], expert_id=1, shard_id='gate')
    gu.weight_loader(gu.weight, w1_full[0, 2304:], expert_id=1, shard_id='up')
    gu.scale_loader(gu.scale, s1_full[0, :2304], expert_id=1, shard_id='gate')
    gu.scale_loader(gu.scale, s1_full[0, 2304:], expert_id=1, shard_id='up')
    dn.weight_loader(dn.weight, w2_full[0], expert_id=1, shard_id='down')
    dn.scale_loader(dn.scale, s2_full[0], expert_id=1, shard_id='down')

    assert torch.equal(gu.weight[1, :288], w1_full[0, 3 * 288:4 * 288])
    assert torch.equal(gu.weight[1, 320:608], w1_full[0, 2304 + 3 * 288:2304 + 4 * 288])
    assert (gu.weight[1, 288:320] == 0).all() and (gu.weight[1, 608:640] == 0).all()
    assert (gu.scale.view(torch.uint8)[1, 288:320] == 0).all() and (gu.scale.view(torch.uint8)[1, 608:640] == 0).all()
    assert torch.equal(dn.weight[1, :, :144], w2_full[0, :, 3 * 144:4 * 144])
    assert (dn.weight[1, :, 144:160] == 0).all()
    assert (dn.scale.view(torch.uint8)[1, :, 9:10] == 0).all()


def test_v41_mega_moe_policy_and_sf_roundtrip_cpu(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega

    # Config validation for target (384, 6) and draft (128, 3).
    mega.V41MegaMoEConfig(5120, 2304, 384, 6, 10.0).validate(ep_size=8)
    mega.V41MegaMoEConfig(5120, 2304, 128, 3, 10.0).validate(ep_size=8)
    with pytest.raises(ValueError, match='ep_size'):
        mega.V41MegaMoEConfig(5120, 2304, 384, 6).validate(ep_size=1)
    with pytest.raises(ValueError, match='top_k'):
        mega.V41MegaMoEConfig(5120, 2304, 384, 16).validate(ep_size=8)

    # Policy checks (mocking ProcessGroup and SM90 + deep_gemm_mega).
    monkeypatch.setattr(mega, '_is_sm90_device', lambda dev=None: True)
    monkeypatch.setattr(mega, 'is_v41_mega_moe_available', lambda: True)
    monkeypatch.setattr(mega, '_is_valid_ep_group', lambda grp, ep: grp is not None and ep > 1)

    for dp, attn_tp, ep in ((8, 1, 8), (1, 8, 8)):
        cfg = SimpleNamespace(dp=dp, attn_tp=attn_tp, moe_tp=1, world_size=ep)
        assert mega.should_use_v41_mega_moe(
            'auto', ep_size=ep, ep_group=object(), dist_config=cfg,
            hidden_dim=5120, ffn_dim=2304, num_experts=384, top_k=6, enable_deterministic=False,
        ) is True
        assert mega.should_use_v41_mega_moe(
            'auto', ep_size=ep, ep_group=object(), dist_config=cfg,
            hidden_dim=5120, ffn_dim=2304, num_experts=384, top_k=6, enable_deterministic=True,
        ) is False

    bad_cfg = SimpleNamespace(dp=1, attn_tp=8, moe_tp=2, world_size=8)
    assert mega.should_use_v41_mega_moe(
        'auto', ep_size=8, ep_group=object(), dist_config=bad_cfg,
        hidden_dim=5120, ffn_dim=2304, num_experts=384, top_k=6, enable_deterministic=False,
    ) is False

    # Zero-extra-VRAM in-place MN-major SF packing + single-expert dirty slice isolation.
    e8 = torch.float8_e8m0fnu
    s_orig = torch.randint(100, 140, (4, 64, 16), dtype=torch.uint8).view(e8)
    sf_mn = mega.pack_e8m0_sf_for_sm90_mega(s_orig)
    assert sf_mn.shape == (4, 64, 4) and sf_mn.dtype == torch.int32
    assert sf_mn.stride() == (64 * 4, 1, 64)

    storage = s_orig.clone()
    mega._store_transformed_sf_inplace(storage, sf_mn, indices=None)
    assert storage.shape == s_orig.shape and storage.dtype == e8
    recovered = mega.view_as_sm90_mega_sf(storage)
    assert recovered.shape == sf_mn.shape and recovered.stride() == sf_mn.stride()
    assert torch.equal(recovered, sf_mn)

    # Partial update on expert 2 ONLY leaves experts 0, 1, 3 bit-exact unchanged.
    snap = storage.view(torch.uint8).clone()
    s_new2 = torch.randint(100, 140, (1, 64, 16), dtype=torch.uint8).view(e8)
    sf_new2 = mega.pack_e8m0_sf_for_sm90_mega(s_new2)
    mega._store_transformed_sf_inplace(storage, sf_new2, indices=[2])
    for untouched in (0, 1, 3):
        assert torch.equal(storage.view(torch.uint8)[untouched], snap[untouched])
    assert torch.equal(mega.view_as_sm90_mega_sf(storage)[2], sf_new2[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA')
@torch.inference_mode()
def test_v41_dual_route_layouts_and_weighted_sum_cuda():
    from lmdeploy.pytorch.kernels.cuda.v41_router import (
        v41_dual_route_layouts,
        v41_moe_weighted_sum,
    )

    torch.manual_seed(91)
    # Empty case
    empty_ids = torch.empty((0, 6), device='cuda', dtype=torch.int32)
    (s0, e0, n0), _ = v41_dual_route_layouts(empty_ids, 384, 16, 16)
    assert s0.numel() == 0 and e0.numel() == 0 and int(n0.item()) == 0

    for t, k, e_num, ba, bb in (
        (1, 6, 384, 16, 16),
        (6, 6, 384, 16, 32),
        (32, 6, 384, 32, 16),  # n=192 exact Triton single-CTA boundary
        (48, 6, 384, 16, 32),  # n=288 general zero-sync GPU fallback
        (40, 6, 384, 24, 48),  # non-pow2 Humming Stream-K block_m sizes
        (8, 3, 128, 8, 16),
    ):
        ids = torch.randint(0, e_num, (t, k), device='cuda', dtype=torch.int32)
        ids[0, -1] = -1
        ids[-1, 0] = e_num  # out-of-range invalid sentinel
        (s1, e1, n1), (s2, e2, n2) = v41_dual_route_layouts(ids, e_num, ba, bb)
        n_tot = t * k
        ids_flat = ids.reshape(-1).cpu().tolist()
        expected = {i for i, eid in enumerate(ids_flat) if 0 <= eid < e_num}
        for s_buf, e_buf, n_pad, blk in ((s1, e1, n1, ba), (s2, e2, n2, bb)):
            npad = int(n_pad.item())
            assert npad % blk == 0
            s_cpu = s_buf[:npad].cpu().tolist()
            e_cpu = e_buf[: npad // blk].cpu().tolist()
            seen = set()
            for pos, flat_i in enumerate(s_cpu):
                if flat_i < n_tot:
                    assert flat_i not in seen
                    assert ids_flat[flat_i] == e_cpu[pos // blk]
                    seen.add(flat_i)
                else:
                    assert flat_i == n_tot
            assert seen == expected

    # CUDA graph capture safety under set_sync_debug_mode('error') for both Triton & fallback paths.
    for t in (6, 48):
        ids_g = torch.randint(0, 384, (t, 6), device='cuda', dtype=torch.int32)
        v41_dual_route_layouts(ids_g, 384, 16, 32)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            torch.cuda.set_sync_debug_mode('error')
            try:
                v41_dual_route_layouts(ids_g, 384, 16, 32)
            finally:
                torch.cuda.set_sync_debug_mode('default')
        g.replay()
        torch.cuda.synchronize()

    # Weighted sum with invalid expert IDs.
    x = torch.randn((8, 6, 512), device='cuda', dtype=torch.bfloat16)
    w = torch.softmax(torch.randn((8, 6), device='cuda', dtype=torch.float32), dim=-1)
    ids = torch.randint(0, 384, (8, 6), device='cuda', dtype=torch.int32)
    ids[0, 1] = -1
    ids[3, 5] = 384
    out = v41_moe_weighted_sum(x, w, ids, 384)
    valid = (ids >= 0) & (ids < 384)
    ref = (x.float() * (w * valid.float()).unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    assert _cos_diff(out, ref) < 1e-5


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_HUMMING), reason='Requires SM90 CUDA + humming-kernels')
@torch.inference_mode()
def test_humming_indexed_tp8_n128_end_to_end_and_lifecycle(monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', 'auto')
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=8, moe_tp=8, moe_tp_rank=2, share_tp_group=True)

    num_experts, hidden_dim, ffn_dim, top_k = 16, 5120, 2304, 6
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert isinstance(layer.impl, v41.HummingIndexedV41MXFP4MoEImpl)
    assert layer.gate_up.valid_local_ffn_dim == 288 and layer.gate_up.local_ffn_dim == 320
    assert layer.impl.act_group_size_w13 == 128 and layer.impl.act_group_size_w2 == 128
    assert layer.impl.supports_fused_shared_out is True

    # Pre-fill with 0xFF (simulating to_empty garbage) before loading full-TP canonical shards.
    layer.gate_up.weight.data.fill_(-1)
    layer.gate_up.scale.data.view(torch.uint8).fill_(0xFF)
    layer.down.weight.data.fill_(-1)
    layer.down.scale.data.view(torch.uint8).fill_(0xFF)

    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=81)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=82)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()
    assert layer.impl._cfg1.shape_n == 640
    assert layer.gate_up.weight.nbytes == num_experts * 640 * hidden_dim // 2
    assert layer.impl._cfg2.shape_k == 384
    assert layer.impl._cfg2.pad_shape_k == 96
    assert layer.impl._cfg2.use_packed_k_layout is True

    # Exact rank-2 local slice reference (rows [2*288 : 3*288] of gate/up, cols [2*288 : 3*288] of down).
    lo, hi = 2 * 288, 3 * 288
    w1_ref = torch.cat([w1_d[:, lo:hi], w1_d[:, ffn_dim + lo:ffn_dim + hi]], dim=1)
    w2_ref = w2_d[:, :, lo:hi]

    torch.manual_seed(83)
    x = torch.randn((6, hidden_dim), device='cuda', dtype=torch.bfloat16) * 0.25
    sh = torch.randn((6, hidden_dim), device='cuda', dtype=torch.bfloat16) * 0.25
    ids = torch.randint(0, num_experts, (6, top_k), device='cuda', dtype=torch.int32)
    ws = torch.softmax(torch.randn((6, top_k), device='cuda', dtype=torch.float32), dim=-1)
    out = layer(x, ws, ids, all_reduce=False)
    ref = _ref_moe(x, ids, ws, w1_ref, w2_ref, swiglu_limit=10.0)
    assert torch.isfinite(out).all()
    assert _cos_diff(out, ref) < 5e-3

    # Fused shared_out addition parity (zero extra add_ kernel launch).
    out_sh = layer(x, ws, ids, shared_out=sh, all_reduce=False)
    ref_sh = ref + sh
    assert torch.isfinite(out_sh).all()
    assert _cos_diff(out_sh, ref_sh) < 5e-3

    # CUDA graph capture + replay under set_sync_debug_mode('error').
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.cuda.set_sync_debug_mode('error')
        try:
            out_cg = layer(x, ws, ids, shared_out=sh, all_reduce=False)
        finally:
            torch.cuda.set_sync_debug_mode('default')
    g.replay()
    torch.cuda.synchronize()
    # Large-M and decode use the very same repack and tuning metadata.
    ptrs = tuple(p.data_ptr() for p in (layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale))
    pf = layer(x.repeat(64, 1), ws.repeat(64, 1), ids.repeat(64, 1), all_reduce=False)
    assert _cos_diff(pf, ref.repeat(64, 1)) < 5e-3
    assert ptrs == tuple(p.data_ptr() for p in (
        layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale))
    # Humming Stream-K uses non-deterministic inter-CTA K reduction (~3e-5 cosine jitter);
    # verify CG replay and sleep/wakeup agree tightly with both eager and FP32 reference.
    assert _cos_diff(out_cg, out_sh) < 5e-4
    assert _cos_diff(out_cg, ref_sh) < 5e-3

    # Sleep(1) offload -> wakeup restore preserves exact parity.
    layer.to('cpu')
    layer.to('cuda')
    out_wake = layer(x, ws, ids, shared_out=sh, all_reduce=False)
    assert _cos_diff(out_wake, out_sh) < 5e-4
    assert _cos_diff(out_wake, ref_sh) < 5e-3

    # RL full weight reload -> update_weights() repacks cleanly with W2 pad_k_to_multiple=128.
    w1_d2, w1_i8_2, s1_e8_2 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=91)
    w2_d2, w2_i8_2, s2_e8_2 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=92)
    _load_layer_weights(layer, w1_i8_2, s1_e8_2, w2_i8_2, s2_e8_2)
    layer.update_weights()
    assert layer.impl._cfg2.use_packed_k_layout is True and layer.impl._cfg2.shape_k == 384
    w1_ref2 = torch.cat([w1_d2[:, lo:hi], w1_d2[:, ffn_dim + lo:ffn_dim + hi]], dim=1)
    w2_ref2 = w2_d2[:, :, lo:hi]
    out_rl = layer(x, ws, ids, shared_out=sh, all_reduce=False)
    ref_rl = _ref_moe(x, ids, ws, w1_ref2, w2_ref2, swiglu_limit=10.0) + sh
    assert _cos_diff(out_rl, ref_rl) < 5e-3


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_HUMMING), reason='Requires SM90 CUDA + humming-kernels')
@torch.inference_mode()
def test_humming_indexed_swiglu_valid_hidden_and_draft_tp8(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.moe.v4_swiglu_quant import v4_swiglu_and_quant_fp8
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    # Direct v4_swiglu_and_quant_fp8(valid_hidden=288, group_size=128) ignores padding poison.
    torch.manual_seed(105)
    gu = torch.randn((257, 640), dtype=torch.bfloat16, device='cuda') * 4.0
    gu[:, 288:320] = 9999.0
    gu[:, 608:640] = -9999.0
    q, s = v4_swiglu_and_quant_fp8(gu, swiglu_limit=10.0, group_size=128, valid_hidden=288)
    assert q.shape == (257, 288) and s.shape == (257, 3)
    gate = gu[:, :288].float().clamp(max=10.0)
    up = gu[:, 320:608].float().clamp(-10.0, 10.0)
    ref_act = (F.silu(gate) * up).to(torch.bfloat16).float()
    deq = q.float() * s.repeat_interleave(128, dim=-1)[:, :288]
    assert _cos_diff(deq, ref_act) < 3e-3

    # Draft TP8 shape (E=128, K=3, H=5120, I=2304 -> valid=288, padded=320 -> W2 K=384 packed).
    monkeypatch.setattr(envs, 'v41_moe_backend', 'auto')
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=8, moe_tp=8, moe_tp_rank=0, share_tp_group=True)
    num_experts, hidden_dim, ffn_dim, top_k = 128, 5120, 2304, 3
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert isinstance(layer.impl, v41.HummingIndexedV41MXFP4MoEImpl)
    assert layer.impl.act_group_size_w2 == 128
    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=111)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=112)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()
    assert layer.impl._cfg2.shape_k == 384 and layer.impl._cfg2.use_packed_k_layout is True

    w1_ref = torch.cat([w1_d[:, :288], w1_d[:, ffn_dim:ffn_dim + 288]], dim=1)
    w2_ref = w2_d[:, :, :288]
    torch.manual_seed(113)
    x = torch.randn((4, hidden_dim), device='cuda', dtype=torch.bfloat16) * 0.25
    sh = torch.randn((4, hidden_dim), device='cuda', dtype=torch.bfloat16) * 0.25
    ids = torch.randint(0, num_experts, (4, top_k), device='cuda', dtype=torch.int32)
    ws = torch.softmax(torch.randn((4, top_k), device='cuda', dtype=torch.float32), dim=-1)
    out = layer(x, ws, ids, shared_out=sh, all_reduce=False)
    ref = _ref_moe(x, ids, ws, w1_ref, w2_ref, swiglu_limit=10.0) + sh
    assert torch.isfinite(out).all()
    assert _cos_diff(out, ref) < 5e-3


@pytest.mark.skipif(
    not (_HAS_SM90 and torch.cuda.device_count() >= 2),
    reason='Requires >=2 SM90 CUDA GPUs for live EP2 MegaMoE test',
)
def test_sm90_v41_mega_moe_ep2_live():
    import os
    import subprocess
    import sys

    from lmdeploy.pytorch.backends.cuda.moe.v41_mega_moe_fp4 import is_v41_mega_moe_available

    if not is_v41_mega_moe_available():
        pytest.skip('deep_gemm_mega >= 2.8.1 not installed')

    script = r"""
import os, socket
import torch
import torch.distributed as dist
import torch.nn.functional as F
from lmdeploy.pytorch.backends.cuda.moe.v41_mega_moe_fp4 import (
    Sm90V41FP4MegaMoE,
    Sm90V41FP4MegaMoEImpl,
    V41MegaMoEConfig,
    view_as_sm90_mega_sf,
)

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

def dequant(w_i8, s_e8):
    lut = FP4_LUT.to(w_i8.device)
    w_u8 = w_i8.view(torch.uint8)
    vals = torch.stack([lut[(w_u8 & 0xF).long()], lut[((w_u8 >> 4) & 0xF).long()]], dim=-1).flatten(-2)
    s_u8 = s_e8.view(torch.uint8).to(torch.int32)
    s_f = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8 - 127)
    return vals.view(*vals.shape[:-1], -1, 32).mul(s_f.unsqueeze(-1)).reshape(vals.shape)

def ref_moe(x, w, ids, w1, s1, w2, s2, limit=10.0):
    T, H = x.shape
    if T == 0:
        return x.new_empty((0, H))
    E, I = w1.shape[0], w2.shape[-1] * 2
    out = torch.zeros((T, H), device=x.device, dtype=torch.float32)
    xf = x.float()
    active = sorted({int(e) for e in ids.reshape(-1).tolist() if 0 <= e < E})
    w1c = {e: dequant(w1[e:e+1], s1[e:e+1])[0] for e in active}
    w2c = {e: dequant(w2[e:e+1], s2[e:e+1])[0] for e in active}
    for t in range(T):
        for k in range(ids.shape[1]):
            e = int(ids[t, k].item())
            if 0 <= e < E:
                gu = F.linear(xf[t:t+1], w1c[e])
                act = F.silu(gu[:, :I].clamp(max=limit)) * gu[:, I:].clamp(-limit, limit)
                out[t] += F.linear(act, w2c[e])[0] * w[t, k].float()
    return out.to(torch.bfloat16)

rank = int(os.environ['RANK'])
world = int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(rank)
dist.init_process_group(backend='nccl')
dev = torch.device(f'cuda:{rank}')
e8 = torch.float8_e8m0fnu

for E, K in ((32, 6), (16, 3)):
    H, I = 5120, 2304
    E_loc = E // world
    off = rank * E_loc
    gen = torch.Generator(device=dev).manual_seed(10 + E)
    w1_all = torch.randint(-128, 127, (E, 2 * I, H // 2), generator=gen, device=dev, dtype=torch.int8)
    s1_all = torch.randint(120, 125, (E, 2 * I, H // 32), generator=gen, device=dev, dtype=torch.uint8).view(e8)
    w2_all = torch.randint(-128, 127, (E, H, I // 2), generator=gen, device=dev, dtype=torch.int8)
    s2_all = torch.randint(120, 125, (E, H, I // 32), generator=gen, device=dev, dtype=torch.uint8).view(e8)

    w1 = w1_all[off:off+E_loc].clone()
    s1 = s1_all[off:off+E_loc].clone()
    w2 = w2_all[off:off+E_loc].clone()
    s2 = s2_all[off:off+E_loc].clone()

    cfg = V41MegaMoEConfig(H, I, E, K, swiglu_limit=10.0)
    runner = Sm90V41FP4MegaMoE(capacity=32, group=dist.group.WORLD, config=cfg, dp_size=world, attn_tp=1)
    impl = Sm90V41FP4MegaMoEImpl(runner=runner, num_local_experts=E_loc, expert_offset=off)

    rw1, rs1, rw2, rs2 = impl.update_weights(w1, s1, w2, s2)
    snap_w1, snap_s1 = rw1.clone(), rs1.view(torch.uint8).clone()
    impl.update_weights(rw1, rs1, rw2, rs2, gate_up_dirty_experts=[], down_dirty_experts=[])
    assert torch.equal(rw1, snap_w1) and torch.equal(rs1.view(torch.uint8), snap_s1)

    xg = torch.Generator(device=dev).manual_seed(77 + rank * 13 + E)
    T_loc = 6 if rank == 0 else 3
    x = torch.randn((T_loc, H), generator=xg, device=dev, dtype=torch.bfloat16) * 0.25
    ids = torch.randint(0, E, (T_loc, K), generator=xg, device=dev, dtype=torch.int32)
    ws = torch.softmax(torch.randn((T_loc, K), generator=xg, device=dev, dtype=torch.float32), dim=-1)
    out = impl.forward(x, ws, ids, rw1, rs1, rw2, rs2)
    ref = ref_moe(x, ws, ids, w1_all, s1_all, w2_all, s2_all)
    assert F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item() > 0.995

    # Dummy rank T=0
    T_d = 3 if rank == 0 else 0
    x_d = x[:T_d]
    out_d = impl.forward(x_d, ws[:T_d], ids[:T_d], rw1, rs1, rw2, rs2)
    assert out_d.shape == (T_d, H)

    # Partial dirty-expert RL reload
    dirty = 1
    untouched_w1, untouched_s1 = rw1[0].clone(), rs1.view(torch.uint8)[0].clone()
    grl = torch.Generator(device=dev).manual_seed(555 + E)
    nw1 = torch.randint(-128, 127, (world, 2 * I, H // 2), generator=grl, device=dev, dtype=torch.int8)
    ns1 = torch.randint(120, 125, (world, 2 * I, H // 32), generator=grl, device=dev, dtype=torch.uint8).view(e8)
    for ri in range(world):
        w1_all[ri * E_loc + dirty].copy_(nw1[ri])
        s1_all.view(torch.uint8)[ri * E_loc + dirty].copy_(ns1.view(torch.uint8)[ri])
    rw1[dirty].copy_(nw1[rank])
    rs1.view(torch.uint8)[dirty].copy_(ns1.view(torch.uint8)[rank])
    impl.update_weights(rw1, rs1, rw2, rs2, gate_up_dirty_experts=[dirty], down_dirty_experts=[])
    assert torch.equal(rw1[0], untouched_w1) and torch.equal(rs1.view(torch.uint8)[0], untouched_s1)

    ids_rl = torch.tensor([[dirty, E_loc + dirty] + [0] * (K - 2)], device=dev, dtype=torch.int32).repeat(2, 1)
    ws_rl = torch.full((2, K), 1.0 / K, device=dev, dtype=torch.float32)
    x_rl = x[:2]
    out_rl = impl.forward(x_rl, ws_rl, ids_rl, rw1, rs1, rw2, rs2)
    ref_rl = ref_moe(x_rl, ws_rl, ids_rl, w1_all, s1_all, w2_all, s2_all)
    assert F.cosine_similarity(out_rl.float().reshape(-1), ref_rl.float().reshape(-1), dim=0).item() > 0.995

    # CG capture/replay + sleep/wakeup + multi-chunk overflow (40 > cap=32)
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cg = impl.forward(x_rl, ws_rl, ids_rl, rw1, rs1, rw2, rs2)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_cg, out_rl)
    del g
    torch.cuda.synchronize()

    impl.release_workspaces()
    impl.restore_workspaces()
    assert torch.equal(impl.forward(x_rl, ws_rl, ids_rl, rw1, rs1, rw2, rs2), out_rl)

    x_ov = torch.randn((40, H), generator=xg, device=dev, dtype=torch.bfloat16) * 0.25
    ids_ov = torch.randint(0, E, (40, K), generator=xg, device=dev, dtype=torch.int32)
    ws_ov = torch.softmax(torch.randn((40, K), generator=xg, device=dev, dtype=torch.float32), dim=-1)
    out_ov = runner.forward(
        x_ov, ws_ov, ids_ov, (rw1, view_as_sm90_mega_sf(rs1)), (rw2, view_as_sm90_mega_sf(rs2)), max_rows_ep=40,
    )
    assert out_ov.shape == (40, H) and torch.isfinite(out_ov).all()
    ref_t = ref_moe(x_ov[32:35], ws_ov[32:35], ids_ov[32:35], w1_all, s1_all, w2_all, s2_all)
    assert F.cosine_similarity(out_ov[32:35].float().reshape(-1), ref_t.float().reshape(-1), dim=0).item() > 0.995

    impl.release_workspaces()

dist.barrier()
dist.destroy_process_group()
if rank == 0:
    print('EP2_MEGAMOE_LIVE_OK')
"""
    import socket
    import tempfile

    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]

    env = os.environ.copy()
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as tf:
        tf.write(script)
        script_path = tf.name
    try:
        run_cmd = [
            sys.executable, '-m', 'torch.distributed.run',
            '--nproc_per_node=2', f'--master_port={port}', script_path,
        ]
        proc = subprocess.run(run_cmd, env=env, capture_output=True, text=True, timeout=240, check=False)
        assert proc.returncode == 0, f'EP2 MegaMoE failed:\nstdout={proc.stdout}\nstderr={proc.stderr}'
        assert 'EP2_MEGAMOE_LIVE_OK' in proc.stdout
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)


def test_unmaterialized_sleep2_wakeup_warmup_guards_cpu(monkeypatch):
    """Untagged wakeup warmup after sleep(2) returns finite zeros without
    crashing, while dirty/partial/meta/deferred states still enforce
    update_weights() loudly."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1, moe_tp_rank=0)

    e, h, ffn, vffn, top_k = 4, 128, 320, 288, 2
    x = torch.randn((3, h), dtype=torch.bfloat16)
    sh = torch.randn((3, h), dtype=torch.bfloat16)
    ws = torch.softmax(torch.randn((3, top_k), dtype=torch.float32), dim=-1)
    ids = torch.randint(0, e, (3, top_k), dtype=torch.int32)
    e8m0 = torch.float8_e8m0fnu

    w1 = torch.empty((e, 2 * ffn, h // 2), dtype=torch.int8)
    s1 = torch.empty((e, 2 * ffn, h // 32), dtype=e8m0)
    w2 = torch.empty((e, h, ffn // 2), dtype=torch.int8)
    s2 = torch.empty((e, h, ffn // 32), dtype=e8m0)

    # 1. HummingIndexedV41MXFP4MoEImpl (including fused shared_out)
    hum_idx = v41.HummingIndexedV41MXFP4MoEImpl(
        top_k=top_k, num_experts=e, hidden_dim=h, ffn_dim=ffn, valid_ffn_dim=vffn,
    )
    out0 = hum_idx.forward(x, ws, ids, w1, s1, w2, s2)
    assert out0.shape == (3, h) and out0.dtype == torch.bfloat16 and torch.equal(out0, torch.zeros_like(x))
    out_sh = hum_idx.forward(x, ws, ids, w1, s1, w2, s2, shared_out=sh)
    assert torch.equal(out_sh, sh)
    assert hum_idx._repacked is False and hum_idx._warned_unrepacked is True

    # Meta weight / deferred repack / half-repacked states must still raise loudly.
    with pytest.raises(RuntimeError, match='requires update_weights'):
        hum_idx.forward(x, ws, ids, w1.to('meta'), s1.to('meta'), w2.to('meta'), s2.to('meta'))
    hum_idx._needs_repack = True
    with pytest.raises(RuntimeError, match='requires update_weights'):
        hum_idx.forward(x, ws, ids, w1, s1, w2, s2)
    hum_idx._needs_repack = False
    hum_idx._gate_up_repacked = True
    with pytest.raises(RuntimeError, match='requires update_weights'):
        hum_idx.forward(x, ws, ids, w1, s1, w2, s2)
    hum_idx.release_weights(drop_residuals=True)
    assert hum_idx._warned_unrepacked is False

    # 2. FlashInferV41MXFP4MoEImpl
    fi = v41.FlashInferV41MXFP4MoEImpl(
        mode='flashinfer_humming', top_k=top_k, num_experts=e, num_local_experts=e,
        hidden_dim=h, ffn_dim=128, expert_offset=0,
    )
    w1_fi = torch.empty((e, 256, h // 2), dtype=torch.int8)
    s1_fi = torch.empty((e, 256, h // 32), dtype=e8m0)
    w2_fi = torch.empty((e, h, 64), dtype=torch.int8)
    s2_fi = torch.empty((e, h, 4), dtype=e8m0)
    assert torch.equal(fi.forward(x, ws, ids, w1_fi, s1_fi, w2_fi, s2_fi), torch.zeros_like(x))
    with pytest.raises(RuntimeError, match='requires update_weights'):
        fi.forward(x, ws, ids, w1_fi.to('meta'), s1_fi.to('meta'), w2_fi, s2_fi)

    # 3. HummingV41EPGemmState (contiguous & masked)
    ep_state = v41.HummingV41EPGemmState(num_local_experts=e, hidden_dim=h, ffn_dim=128)
    assert torch.equal(
        ep_state.forward_contiguous(x, [1, 1, 1, 0], w1_fi, s1_fi, w2_fi, s2_fi),
        torch.zeros_like(x),
    )
    a_q = torch.empty((e, 2, h), dtype=torch.float8_e4m3fn)
    a_s = torch.ones((e, 2, h // 128), dtype=torch.float32)
    masked_m = torch.ones((e,), dtype=torch.int32)
    out_m = ep_state.forward_masked((a_q, a_s), masked_m, 2, w1_fi, s1_fi, w2_fi, s2_fi)
    assert out_m.shape == (e, 2, h) and out_m.dtype == torch.bfloat16 and (out_m == 0).all()
    with pytest.raises(RuntimeError, match='requires update_weights'):
        ep_state.forward_contiguous(x, [1, 1, 1, 0], w1_fi.to('meta'), s1_fi, w2_fi, s2_fi)

    # 4. Sm90V41FP4MegaMoEImpl
    fake_runner = SimpleNamespace(
        ep_size=8, group=None, num_experts=e * 8, hidden_size=h, intermediate_size=128,
        top_k=top_k, swiglu_limit=10.0, dp_size=8, attn_tp=1,
        release_workspaces=lambda: None, restore_workspaces=lambda: None,
    )
    mega_impl = mega.Sm90V41FP4MegaMoEImpl(runner=fake_runner, num_local_experts=e, expert_offset=0)
    assert torch.equal(mega_impl.forward(x, ws, ids, w1_fi, s1_fi, w2_fi, s2_fi), torch.zeros_like(x))
    with pytest.raises(RuntimeError, match='requires update_weights'):
        mega_impl.forward(x, ws, ids, w1_fi.to('meta'), s1_fi, w2_fi, s2_fi)
    mega_impl.release_weights(drop_residuals=True)
    assert mega_impl._warned_unrepacked is False

    # 5. End-to-end FusedMoEV4FP4 wrapper: clean unmaterialized warmup passes, dirty-before-finalize raises!
    layer = FusedMoEV4FP4(h, 256, e, top_k, swiglu_limit=10.0, device='cpu', enable_v41_mxfp4=False)
    layer.impl = v41.HummingIndexedV41MXFP4MoEImpl(
        top_k=top_k, num_experts=e, hidden_dim=h, ffn_dim=layer.gate_up.local_ffn_dim,
        valid_ffn_dim=layer.gate_up.valid_local_ffn_dim,
    )
    out_w = layer(x, ws, ids, shared_out=sh, all_reduce=False)
    assert torch.equal(out_w, sh)
    assert layer.gate_up._repacked is False and layer.down._repacked is False

    # Loading even a single shard sets _has_dirty -> forward() MUST raise until update_weights() runs.
    gate_w = torch.zeros((256, h // 2), dtype=torch.int8)
    layer.gate_up.weight_loader(layer.gate_up.weight, gate_w, expert_id=0, shard_id='gate')
    assert layer.gate_up._has_dirty is True
    with pytest.raises(RuntimeError, match='update_weights'):
        layer(x, ws, ids, shared_out=sh, all_reduce=False)


def test_a03_unmaterialized_warmup_rejects_real_step_and_capture_cpu(monkeypatch):
    """A03: unmaterialized warmup allows None/is_dummy=True but rejects real requests and CUDA graph capture."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega

    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1, moe_tp_rank=0)

    e, h, ffn, top_k = 4, 128, 128, 2
    x = torch.randn((2, h), dtype=torch.bfloat16)
    ws = torch.softmax(torch.randn((2, top_k), dtype=torch.float32), dim=-1)
    ids = torch.randint(0, e, (2, top_k), dtype=torch.int32)
    e8m0 = torch.float8_e8m0fnu
    w1 = torch.empty((e, 2 * ffn, h // 2), dtype=torch.int8)
    s1 = torch.empty((e, 2 * ffn, h // 32), dtype=e8m0)
    w2 = torch.empty((e, h, ffn // 2), dtype=torch.int8)
    s2 = torch.empty((e, h, ffn // 32), dtype=e8m0)
    a_q = torch.empty((e, 2, h), dtype=torch.float8_e4m3fn)
    a_s = torch.ones((e, 2, h // 128), dtype=torch.float32)
    masked_m = torch.ones((e,), dtype=torch.int32)

    hum_idx = v41.HummingIndexedV41MXFP4MoEImpl(top_k=top_k, num_experts=e, hidden_dim=h, ffn_dim=ffn)
    fi = v41.FlashInferV41MXFP4MoEImpl(
        mode='flashinfer_humming', top_k=top_k, num_experts=e, num_local_experts=e,
        hidden_dim=h, ffn_dim=ffn, expert_offset=0,
    )
    ep_state = v41.HummingV41EPGemmState(num_local_experts=e, hidden_dim=h, ffn_dim=ffn)
    fake_runner = SimpleNamespace(
        ep_size=8, group=None, num_experts=e * 8, hidden_size=h, intermediate_size=ffn,
        top_k=top_k, swiglu_limit=10.0, dp_size=8, attn_tp=1,
        release_workspaces=lambda: None, restore_workspaces=lambda: None,
    )
    mega_impl = mega.Sm90V41FP4MegaMoEImpl(runner=fake_runner, num_local_experts=e, expert_offset=0)

    def _set_step_ctx(ctx):
        mgr = SimpleNamespace(current_context=lambda: ctx)
        monkeypatch.setattr(v41, 'get_step_ctx_manager', lambda: mgr)
        monkeypatch.setattr(mega, 'get_step_ctx_manager', lambda: mgr)

    # Non-dummy real request MUST raise RuntimeError across all 4 backends.
    _set_step_ctx(SimpleNamespace(is_dummy=False))
    with pytest.raises(RuntimeError, match='requires update_weights'):
        hum_idx.forward(x, ws, ids, w1, s1, w2, s2)
    with pytest.raises(RuntimeError, match='requires update_weights'):
        fi.forward(x, ws, ids, w1, s1, w2, s2)
    with pytest.raises(RuntimeError, match='requires update_weights'):
        ep_state.forward_contiguous(x, [1, 1, 0, 0], w1, s1, w2, s2)
    with pytest.raises(RuntimeError, match='requires update_weights'):
        ep_state.forward_masked((a_q, a_s), masked_m, 2, w1, s1, w2, s2)
    with pytest.raises(RuntimeError, match='requires update_weights'):
        mega_impl.forward(x, ws, ids, w1, s1, w2, s2)

    # Dummy warmup step (is_dummy=True) MUST pass and return finite zeros.
    _set_step_ctx(SimpleNamespace(is_dummy=True))
    assert torch.equal(hum_idx.forward(x, ws, ids, w1, s1, w2, s2), torch.zeros_like(x))
    assert torch.equal(fi.forward(x, ws, ids, w1, s1, w2, s2), torch.zeros_like(x))
    assert torch.equal(ep_state.forward_contiguous(x, [1, 1, 0, 0], w1, s1, w2, s2), torch.zeros_like(x))
    assert (ep_state.forward_masked((a_q, a_s), masked_m, 2, w1, s1, w2, s2) == 0).all()
    assert torch.equal(mega_impl.forward(x, ws, ids, w1, s1, w2, s2), torch.zeros_like(x))

    # Active CUDA graph capture MUST reject unmaterialized warmup even when is_dummy=True.
    fake_cuda_dev = torch.device('cuda:0')
    fake_cuda_t = SimpleNamespace(device=fake_cuda_dev, is_cuda=True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert hum_idx._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is False
    assert fi._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is False
    assert ep_state._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is False
    assert mega_impl._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is False

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    assert hum_idx._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is True
    assert fi._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is True
    assert ep_state._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is True
    assert mega_impl._is_unmaterialized_warmup(fake_cuda_t, fake_cuda_t, fake_cuda_dev) is True


def test_a04_dp_tp_gather_reduce_scatter_and_shared_out_cpu(monkeypatch):
    """A04: DP_TP gathers inputs, disables fused_shared, runs moe_reduce first, then adds local shared_out."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.config import TPMode
    from lmdeploy.pytorch.nn.moe import v4_fp4 as moe_mod

    tp_gpu_group = object()
    gather_gpu_group = object()
    dist_cfg = SimpleNamespace(
        dp=2, ep=1, tp=4, attn_tp=2, mlp_tp=4, moe_tp=4, world_size=4,
        enable_eplb=False, moe_tp_mode=TPMode.DP_TP,
        get_tp_by_layer=lambda layer: (4, TPMode.DP_TP) if layer == 'moe' else (2, TPMode.DEFAULT),
    )
    moe_group = SimpleNamespace(rank=1, gpu_group=tp_gpu_group, gpu_gather_group=gather_gpu_group)
    attn_group = SimpleNamespace(rank=1, gpu_group=object())
    dist_ctx = SimpleNamespace(
        dist_config=dist_cfg, ep_rank=0, ep_gpu_group=None,
        moe_tp_group=moe_group, attn_tp_group=attn_group,
    )
    monkeypatch.setattr(
        'lmdeploy.pytorch.distributed.get_dist_manager',
        lambda: SimpleNamespace(current_context=lambda: dist_ctx, current_config=lambda: dist_cfg),
    )
    monkeypatch.setattr('lmdeploy.pytorch.nn.moe.v4_fp4.get_dist_manager',
                        lambda: SimpleNamespace(current_context=lambda: dist_ctx))
    monkeypatch.setattr('lmdeploy.pytorch.nn.moe.v4_fp4.get_ep_world_rank', lambda: (1, 0))
    monkeypatch.setattr('lmdeploy.pytorch.nn.moe.v4_fp4.get_tp_world_rank', lambda layer=None: (4, 1))

    layer = moe_mod.FusedMoEV4FP4(
        hidden_dim=64, ffn_dim=512, num_experts=4, top_k=2, swiglu_limit=10.0,
        device=torch.device('cpu'), enable_v41_mxfp4=False,
    )
    events: list[tuple] = []

    class _SpyImpl:
        supports_fused_shared_out = True
        requires_weight_repack = False
        _repacked = True

        def forward(self, hidden_states, topk_weights, topk_ids, w1, s1, w2, s2, shared_out=None):
            events.append(('impl_forward', tuple(hidden_states.shape), shared_out is not None))
            return hidden_states * 2.0

    layer.impl = _SpyImpl()

    def _fake_gather(h, w, ids, group=None):
        events.append(('gather', tuple(h.shape), group))
        # Simulate gathering 2 DP ranks (local 2 tokens -> gathered 5 tokens).
        pad_h = torch.ones((3, h.size(1)), dtype=h.dtype)
        pad_w = torch.ones((3, w.size(1)), dtype=w.dtype)
        pad_ids = torch.zeros((3, ids.size(1)), dtype=ids.dtype)
        return torch.cat([h, pad_h], dim=0), torch.cat([w, pad_w], dim=0), torch.cat([ids, pad_ids], dim=0)

    def _fake_reduce(out, rank, tp_mode, group=None):
        events.append(('reduce', tuple(out.shape), rank, tp_mode, group))
        assert tp_mode == TPMode.DP_TP
        return out[:2].clone() + 1.0

    monkeypatch.setattr(moe_mod, 'moe_gather_inputs', _fake_gather)
    monkeypatch.setattr(moe_mod, 'moe_reduce', _fake_reduce)

    x_local = torch.full((2, 64), 3.0, dtype=torch.bfloat16)
    sh_local = torch.full((2, 64), 0.5, dtype=torch.bfloat16)
    w_local = torch.full((2, 2), 0.5, dtype=torch.float32)
    ids_local = torch.zeros((2, 2), dtype=torch.int32)

    out = layer(x_local, w_local, ids_local, shared_out=sh_local, all_reduce=True)
    assert out.shape == (2, 64)
    # Expected: (x_local * 2.0) reduced (+1.0) = 7.0, then + sh_local (0.5) = 7.5.
    assert torch.equal(out, torch.full((2, 64), 7.5, dtype=torch.bfloat16))
    assert events == [
        ('gather', (2, 64), gather_gpu_group),
        ('impl_forward', (5, 64), False),
        ('reduce', (5, 64), 1, TPMode.DP_TP, tp_gpu_group),
    ]

    # When gpu_gather_group is None, falls back to self.tp_group.
    events.clear()
    layer.gather_group = None
    out2 = layer(x_local, w_local, ids_local, shared_out=None, all_reduce=True)
    assert torch.equal(out2, torch.full((2, 64), 7.0, dtype=torch.bfloat16))
    assert events[0] == ('gather', (2, 64), tp_gpu_group)

    # all_reduce=False with mismatched local shared_out raises loudly instead of silent mismatch.
    with pytest.raises(ValueError, match='shared_out shape'):
        layer(x_local, w_local, ids_local, shared_out=sh_local, all_reduce=False)


def test_a08_a10_cute_mxfp8_gemv_guards_cpu(monkeypatch):
    """A08 + A10: reject non-E4M3FN weights in packer and validate
    out/device/stride/aliasing in GEMV."""
    from lmdeploy.pytorch.kernels.cuda import v41_mxfp8_gemv as gemv_mod

    s = torch.ones((2, 4), dtype=torch.float32)
    w_e4 = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)
    w_e5 = torch.zeros((64, 128), dtype=torch.float8_e5m2)
    w_i8 = torch.zeros((64, 128), dtype=torch.int8)

    packed = gemv_mod.pack_mxfp8_weight(w_e4, s)
    assert packed is not None
    pw, ps = packed

    # A10: float8_e5m2 and non-E4M3FN dtypes MUST raise ValueError.
    with pytest.raises(ValueError, match='float8_e4m3fn'):
        gemv_mod.pack_mxfp8_weight(w_e5, s)
    with pytest.raises(ValueError, match='float8_e4m3fn'):
        gemv_mod.pack_mxfp8_weight(w_i8, s)
    with pytest.raises(ValueError, match='float8_e4m3fn'):
        gemv_mod.pack_wo_a_mxfp8(w_e5.unsqueeze(0), s.unsqueeze(0))

    # A08: mxfp8_gemv raises ValueError for invalid out dtype/stride/aliasing/device/non-CUDA.
    x = torch.randn((4, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='bfloat16'):
        gemv_mod.mxfp8_gemv(x, pw, ps, out=torch.empty((4, 64), dtype=torch.float32))
    with pytest.raises(ValueError, match='out shape'):
        gemv_mod.mxfp8_gemv(x, pw, ps, out=torch.empty((4, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='stride'):
        gemv_mod.mxfp8_gemv(x, pw, ps, out=torch.empty((64, 4), dtype=torch.bfloat16).t())
    with pytest.raises(ValueError, match='stride'):
        gemv_mod.mxfp8_gemv(x, pw, ps, out=torch.empty((1, 64), dtype=torch.bfloat16).expand(4, 64))
    with pytest.raises(ValueError, match='same device'):
        gemv_mod.mxfp8_gemv(x, pw, ps, out=torch.empty((4, 64), dtype=torch.bfloat16, device='meta'))
    with pytest.raises(ValueError, match='same device'):
        gemv_mod.mxfp8_gemv(x, pw, ps, counters=torch.empty((4,), dtype=torch.int32, device='meta'))
    with pytest.raises(ValueError, match='CUDA'):
        gemv_mod.mxfp8_gemv(x, pw, ps, out=torch.empty((4, 64), dtype=torch.bfloat16))

    # Aliasing/overlap between out and x MUST raise ValueError.
    shared_buf = torch.empty((4, 128), dtype=torch.bfloat16)
    x_alias = shared_buf[:, :128]
    out_overlap = shared_buf[:, :64]
    with pytest.raises(ValueError, match='alias|overlap'):
        gemv_mod.mxfp8_gemv(x_alias, pw, ps, out=out_overlap)

    # try_cute_mxfp8_gemv returns None (never False) on CPU and on any CUDA guard failure.
    assert gemv_mod.try_cute_mxfp8_gemv(x, pw, ps) is None

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor, *, dev: str = 'cuda:0', is_cuda: bool = True, ptr: int | None = None):
            self._t = t
            self.device = torch.device(dev)
            self.is_cuda = is_cuda
            self._ptr = (t.data_ptr() if ptr is None else ptr)

        @property
        def ndim(self):
            return self._t.ndim

        @property
        def shape(self):
            return self._t.shape

        @property
        def dtype(self):
            return self._t.dtype

        def stride(self, dim=None):
            return self._t.stride() if dim is None else self._t.stride(dim)

        def is_contiguous(self):
            return self._t.is_contiguous()

        def numel(self):
            return self._t.numel()

        def element_size(self):
            return self._t.element_size()

        def data_ptr(self):
            return self._ptr

    monkeypatch.setattr(gemv_mod, 'is_cute_mxfp8_gemv_enabled', lambda: True)
    monkeypatch.setattr(gemv_mod, 'is_cute_mxfp8_gemv_available', lambda dev=None: True)
    called = []
    monkeypatch.setattr(gemv_mod, 'mxfp8_gemv', lambda *a, **kw: (called.append(True), 'OK')[1])

    fx = _FakeCudaTensor(x, ptr=0x10000)
    fpw = _FakeCudaTensor(pw, ptr=0x20000)
    fps = _FakeCudaTensor(ps, ptr=0x30000)
    fok_out = _FakeCudaTensor(torch.empty((4, 64), dtype=torch.bfloat16), ptr=0x40000)
    fok_ctr = _FakeCudaTensor(torch.zeros((4,), dtype=torch.int32), ptr=0x50000)

    assert gemv_mod.try_cute_mxfp8_gemv(fx, fpw, fps, out=fok_out, counters=fok_ctr) == 'OK'
    assert len(called) == 1
    called.clear()

    # Wrong out dtype, non-CUDA out, mismatched devices, bad out strides, and aliased out all return None.
    bad_cases = [
        dict(out=_FakeCudaTensor(torch.empty((4, 64), dtype=torch.float32), ptr=0x40000)),
        dict(out=_FakeCudaTensor(torch.empty((4, 64), dtype=torch.bfloat16), dev='cpu', is_cuda=False, ptr=0x40000)),
        dict(out=_FakeCudaTensor(torch.empty((4, 64), dtype=torch.bfloat16), dev='cuda:1', ptr=0x40000)),
        dict(out=_FakeCudaTensor(torch.empty((64, 4), dtype=torch.bfloat16).t(), ptr=0x40000)),
        dict(out=_FakeCudaTensor(torch.empty((1, 64), dtype=torch.bfloat16).expand(4, 64), ptr=0x40000)),
        dict(out=_FakeCudaTensor(torch.empty((4, 64), dtype=torch.bfloat16), ptr=0x10000)),
        dict(counters=_FakeCudaTensor(torch.zeros((4,), dtype=torch.int32), dev='cuda:1', ptr=0x50000)),
        dict(counters=_FakeCudaTensor(torch.zeros((4,), dtype=torch.int32), dev='cpu', is_cuda=False, ptr=0x50000)),
    ]
    for kw in bad_cases:
        assert gemv_mod.try_cute_mxfp8_gemv(fx, fpw, fps, **kw) is None
    assert called == []


def test_a11_ue8m0_code0_and_code255_decode_cpu():
    """A11: UE8M0 code=0 decodes to exact 2^-127 (0x00400000) and code=255 to NaN (0x7fc00000)."""
    import inspect

    from lmdeploy.pytorch.kernels.cuda import blocked_gemv_fp8
    from lmdeploy.pytorch.kernels.cuda.moe import v4_fp4 as v4_fp4_k

    all_codes = torch.arange(256, dtype=torch.uint8)
    decoded_u8 = v4_fp4_k.decode_ue8m0_to_fp32(all_codes)
    decoded_e8 = v4_fp4_k.decode_ue8m0_to_fp32(all_codes.view(torch.float8_e8m0fnu))
    ref = all_codes.view(torch.float8_e8m0fnu).float()

    assert torch.equal(decoded_u8.view(torch.int32), decoded_e8.view(torch.int32))
    # Code 0 -> 2^-127 (0x00400000 subnormal), NOT 0.0.
    assert int(decoded_u8[0].view(torch.int32).item()) == 0x00400000
    assert decoded_u8[0].item() == 2.0 ** -127
    # Codes 1..254 -> exact 2^(c - 127).
    assert torch.equal(decoded_u8[1:255], ref[1:255])
    # Code 255 -> quiet NaN (0x7fc00000), NOT +Inf.
    assert torch.isnan(decoded_u8[255])
    assert int(decoded_u8[255].view(torch.int32).item()) == 0x7FC00000

    # Verify Triton FP4 kernel source uses explicit 0x00400000 / 0x7FC00000 bitcast paths.
    triton_src = inspect.getsource(v4_fp4_k.fused_moe_v4_fp4_kernel.fn)
    assert '0x00400000' in triton_src
    assert '0x7FC00000' in triton_src

    # Verify CUDA blocked_gemv_fp8 kernel handles code=0 in two FTZ-safe normal FP32 steps and NaN cleanly.
    cuda_src = blocked_gemv_fp8._CUDA_SRC
    assert '0x00400000u' in cuda_src
    assert '1.0842021724855044e-19f' in cuda_src
    assert '5.421010862427522e-20f' in cuda_src
    assert '__fmul_rn' in cuda_src
    assert '0x7fc00000' in cuda_src
    # Numerical check: two normal-FP32 steps recover exact 2^-127 scaling without subnormal operand FTZ.
    dot = torch.tensor([1e20], dtype=torch.float32)
    two_step = (dot * (2.0 ** -63)) * (2.0 ** -64)
    assert torch.isfinite(two_step).all() and two_step.item() > 0.0
    assert abs(two_step.item() - (1e20 * (2.0 ** -127))) / (1e20 * (2.0 ** -127)) < 1e-6


def test_a12_abort_weight_update_blocks_forward_until_full_update_cpu(monkeypatch):
    """A12: abort_weight_update() clears dirty masks and poisons forward() until full update_weights() succeeds."""
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1, moe_tp_rank=0)

    e, h, ffn, top_k = 2, 128, 128, 2
    layer = FusedMoEV4FP4(h, ffn, e, top_k, swiglu_limit=10.0, device=torch.device('cpu'), enable_v41_mxfp4=False)

    class _FakeRepackImpl:
        requires_weight_repack = True
        supports_partial_expert_repack = True
        supports_fused_shared_out = False

        def __init__(self):
            self._gate_up_repacked = False
            self._down_repacked = False
            self._needs_repack = False
            self.mark_calls: list[tuple[bool, bool]] = []
            self.update_calls: list[tuple[object, object]] = []

        @property
        def _repacked(self):
            return self._gate_up_repacked and self._down_repacked

        def mark_unrepacked(self, *, gate_up: bool = True, down: bool = True):
            self.mark_calls.append((gate_up, down))
            if gate_up:
                self._gate_up_repacked = False
            if down:
                self._down_repacked = False

        def update_weights(self, w1, s1, w2, s2, *, gate_up_dirty_experts=None, down_dirty_experts=None):
            self.update_calls.append((gate_up_dirty_experts, down_dirty_experts))
            if not self._needs_repack:
                self._gate_up_repacked = True
                self._down_repacked = True
            return w1, s1, w2, s2

        def forward(self, hidden_states, topk_weights, topk_ids, w1, s1, w2, s2):
            return torch.zeros_like(hidden_states)

    impl = _FakeRepackImpl()
    layer.impl = impl

    _, w1_i8, s1_e8 = _make_mxfp4(e, 2 * ffn, h, device='cpu', seed=201, need_dense=False)
    _, w2_i8, s2_e8 = _make_mxfp4(e, h, ffn, device='cpu', seed=202, need_dense=False)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()

    x = torch.randn((2, h), dtype=torch.bfloat16)
    ws = torch.full((2, top_k), 0.5, dtype=torch.float32)
    ids = torch.zeros((2, top_k), dtype=torch.int32)

    # Clean abort is a no-op and does NOT poison forward().
    assert layer._aborted_dirty is False
    layer.abort_weight_update()
    assert layer._aborted_dirty is False
    assert torch.equal(layer(x, ws, ids, all_reduce=False), torch.zeros_like(x))

    # Partial write followed by abort_weight_update() clears dirty masks and blocks forward().
    layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[0, :ffn], expert_id=0, shard_id='gate')
    assert layer.gate_up._has_dirty is True
    layer.abort_weight_update()
    assert layer.gate_up._has_dirty is False
    assert layer.gate_up._dirty_w == [0] * e and layer.gate_up._dirty_s == [0] * e
    assert layer.down._dirty_w == [0] * e and layer.down._dirty_s == [0] * e
    assert layer._aborted_dirty is True
    assert impl.mark_calls[-1] == (True, False)
    with pytest.raises(RuntimeError, match='aborted'):
        layer(x, ws, ids, all_reduce=False)

    # Finalizing without reloading all local experts MUST raise and keep _aborted_dirty poisoned.
    with pytest.raises(RuntimeError, match='aborted gate_up'):
        layer.update_weights()
    assert layer._aborted_dirty is True

    # Incomplete recovery reload MUST fail update_weights() and keep _aborted_dirty poisoned.
    layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[0, :ffn], expert_id=0, shard_id='gate')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    assert layer._aborted_dirty is True
    with pytest.raises(RuntimeError, match='aborted'):
        layer(x, ws, ids, all_reduce=False)

    # Deferred update_weights (_needs_repack=True) MUST NOT clear _aborted_dirty prematurely.
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    impl._needs_repack = True
    layer.update_weights()
    assert layer._aborted_dirty is True

    # Completing full non-deferred update_weights() clears _aborted_dirty and unblocks forward().
    impl._needs_repack = False
    layer.update_weights()
    assert layer._aborted_dirty is False
    assert impl.update_calls[-1][0] is None  # forced full repack for aborted gate_up
    assert torch.equal(layer(x, ws, ids, all_reduce=False), torch.zeros_like(x))


def test_a14_stream_keyed_scratch_caches_cpu(monkeypatch):
    """A14: router gate scratch and GEMV counter caches isolate concurrent CUDA streams."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.kernels.cuda import v41_mxfp8_gemv as gemv_mod
    from lmdeploy.pytorch.kernels.cuda import v41_router_cuda as router_mod

    monkeypatch.setattr(router_mod, '_GATE_SCRATCH_CACHE', {})
    monkeypatch.setattr(gemv_mod, '_SHARED_COUNTERS_CACHE', {})

    cur_stream = [1001]
    capturing = [False]
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda dev=None: SimpleNamespace(cuda_stream=cur_stream[0]))
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: capturing[0])

    # 1. Router scratch cache isolates streams 1001 vs 2002.
    s1 = router_mod._get_gate_scratch(torch.device('cpu'))
    assert s1 is not None and (0, 1001) in router_mod._GATE_SCRATCH_CACHE
    assert router_mod._get_gate_scratch(torch.device('cpu')) is s1

    cur_stream[0] = 2002
    s2 = router_mod._get_gate_scratch(torch.device('cpu'))
    assert s2 is not None and s2 is not s1
    assert s2[0].data_ptr() != s1[0].data_ptr()
    assert (0, 2002) in router_mod._GATE_SCRATCH_CACHE

    # 2. GEMV shared counters cache isolates streams 1001 vs 2002 and avoids caching during capture.
    cur_stream[0] = 1001
    c1 = gemv_mod._shared_counters(0, 16, device='cpu')
    assert gemv_mod._shared_counters(0, 16, device='cpu') is c1
    assert (0, 1001) in gemv_mod._SHARED_COUNTERS_CACHE

    cur_stream[0] = 2002
    c2 = gemv_mod._shared_counters(0, 16, device='cpu')
    assert c2 is not c1 and c2.data_ptr() != c1.data_ptr()
    assert (0, 2002) in gemv_mod._SHARED_COUNTERS_CACHE

    cur_stream[0] = 3003
    capturing[0] = True
    c_cap = gemv_mod._shared_counters(0, 16, device='cpu')
    assert c_cap.shape == (gemv_mod.COUNTERS,)
    assert (0, 3003) not in gemv_mod._SHARED_COUNTERS_CACHE


def test_humming_w13_byte_budget_and_staged_reload(monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4, V4ExpertTPWeights

    _patch_dist(monkeypatch, attn_tp=8, moe_tp=8, moe_tp_rank=3)
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda *_: True)
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: True)
    sizes = []
    for align, width in ((64, 640), (128, 768)):
        monkeypatch.setenv('LMDEPLOY_V41_HUMMING_W13_PAD_ALIGN', str(align))
        assert v41.should_use_v41_humming_indexed(
            'auto', ep_size=1, tp=8, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
        ) == (True, 288, width // 2)
        pair = V4ExpertTPWeights(4, 5120, 2304, 'gate_up', torch.device('meta'), align)
        sizes.append(pair.weight.nbytes + pair.scale.nbytes)
    assert sizes[0] * 6 == sizes[1] * 5

    layer = FusedMoEV4FP4(128, 2304, 4, 2, device='cpu')
    layer.impl = v41.HummingIndexedV41MXFP4MoEImpl(
        top_k=2, num_experts=4, hidden_dim=128, ffn_dim=320, valid_ffn_dim=288)
    for name in ('gate_up', 'down'):
        pair = V4ExpertTPWeights(4, 128, 2304, name, torch.device('cpu'), 64)
        pair.set_partial_repack_staging(True)
        pair.update(torch.zeros(4, 32, dtype=torch.int32), torch.zeros(4, 8, dtype=torch.uint8), repacked=True)
        setattr(layer, name, pair)
    layer.impl._gate_up_repacked = layer.impl._down_repacked = True
    gu = layer.gate_up
    ptr = gu.weight.data_ptr()
    w = torch.ones(2304, 64, dtype=torch.int8)
    scale = torch.full((2304, 4), 127, dtype=torch.uint8)
    gu.weight_loader(gu.weight, w, 2, 'gate')
    with pytest.raises(RuntimeError, match='Incomplete canonical reload'):
        layer.update_weights()
    gu.weight_loader(gu.weight, w * 2, 2, 'up')
    for shard in ('gate', 'up'):
        gu.scale_loader(gu.scale, scale, 2, shard)
    assert gu.get_dirty_experts() == [2]
    sw, ss = gu.staged_pair([2])
    assert sw.shape == (1, 640, 64) and ss.shape == (1, 640, 4)
    assert (sw[0, :288] == 1).all() and (sw[0, 320:608] == 2).all()
    for t in (sw, ss.view(torch.uint8)):
        assert not t.view(2, 320, -1)[:, 288:].any()
    assert gu.weight.data_ptr() == ptr and not gu.weight.any() and not gu.scale.any()
    layer.abort_weight_update()
    assert not gu._staged_w and not gu._staged_s
    with pytest.raises(RuntimeError, match='aborted'):
        layer.update_weights()
    with pytest.raises(RuntimeError, match='aborted'):
        layer(None, None, None)


def test_humming_dirty_pair_transaction_and_scalar_ws2(monkeypatch):
    impl = v41.HummingIndexedV41MXFP4MoEImpl(top_k=2, num_experts=4, hidden_dim=128, ffn_dim=320, valid_ffn_dim=288)
    calls = []
    channel = False

    def transform(w, scale, rows, cols, group, *, is_gate_up, pad_k_to_multiple):
        calls.append((len(w), rows, cols, pad_k_to_multiple))
        is_channel = channel and not is_gate_up
        cfg = SimpleNamespace(weight_scale_2_type='CHANNEL' if is_channel else 'TENSOR')
        ws2 = w[:, 0].float()
        if is_channel:
            ws2 = ws2[:, None].expand(-1, 128).contiguous()
        return cfg, w.int() * 2, scale.clone(), ws2, []

    monkeypatch.setattr(impl, '_transform_pair', transform)
    tensors = tuple(torch.zeros(4, 4, dtype=torch.uint8) for _ in range(4))
    packed = impl._repack_pairs(tensors, None, None, None, None)
    assert calls == [(4, 640, 128, 0), (4, 128, 288, 128)]
    ptrs = [t.data_ptr() for t in (*packed, impl._ws2_1, impl._ws2_2)]
    impl.update_weights(*packed, gate_up_dirty_experts=[], down_dirty_experts=[])
    assert len(calls) == 2
    for dirty in ([2], [0, 3], [0, 1, 2, 3]):
        staged = (torch.full((len(dirty), 4), len(dirty), dtype=torch.uint8),) * 2
        packed = impl._repack_pairs(packed, dirty, dirty, staged, staged)
        assert calls[-2:] == [(len(dirty), 640, 128, 0), (len(dirty), 128, 288, 128)]
        assert [t.data_ptr() for t in (*packed, impl._ws2_1, impl._ws2_2)] == ptrs
        assert (impl._ws2_2[dirty] == len(dirty)).all()
        assert (packed[0][dirty] == 2 * len(dirty)).all()
    channel = True
    with pytest.raises(RuntimeError, match='weight_scale_2_type.*Reload all experts'):
        impl._repack_pairs(packed, [1], [1], [t[:1] for t in tensors[:2]], [t[:1] for t in tensors[2:]])
    assert (packed[0] == 8).all()  # incompatible W2 did not partially commit W13
    impl._repack_pairs(packed, [], list(range(4)), None, tensors[2:])
    assert impl._ws2_2.shape == (4, 128)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_HUMMING), reason='Requires SM90 + Humming')
@torch.inference_mode()
@pytest.mark.parametrize('source', ['cpu', 'cuda'])
def test_humming_indexed_dirty_parity_with_full_transform(monkeypatch, source):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    _patch_dist(monkeypatch, attn_tp=8, moe_tp=8, moe_tp_rank=1, share_tp_group=True)
    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'humming_indexed')
    monkeypatch.setenv('LMDEPLOY_V41_HUMMING_W13_PAD_ALIGN', '64')

    def make_layer():
        return FusedMoEV4FP4(5120, 2304, 4, 2, device='cuda', enable_v41_mxfp4=True)

    def weights(seed):
        return (*_make_mxfp4(4, 4608, 5120, seed=seed, need_dense=False)[1:],
                *_make_mxfp4(4, 5120, 2304, seed=seed + 1, need_dense=False)[1:])

    def live(layer):
        return [t for t in (layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
                            layer.impl._ws2_1, layer.impl._ws2_2) if t is not None]

    layer = make_layer()
    canonical = weights(41)
    _load_layer_weights(layer, *canonical)
    layer.update_weights()
    ptrs = [t.data_ptr() for t in live(layer)]
    for dirty in ([1], [0, 3], list(range(4))):
        old = [t.clone() for t in live(layer)]
        new = tuple(t.to(source) for t in weights(44 + len(dirty)))
        for i in dirty:
            for dst, src in zip(canonical, new):
                dst[i].copy_(src[i])
            target = SimpleNamespace(expert_offset=i, gate_up=layer.gate_up, down=layer.down)
            _load_layer_weights(target, *(t[i:i + 1] for t in new))
        assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(old, live(layer)))
        layer.update_weights()
        layer.update_weights()
        assert [t.data_ptr() for t in live(layer)] == ptrs
        assert not layer.gate_up._staged_w and not layer.down._staged_s
        ref = make_layer()
        _load_layer_weights(ref, *canonical)
        ref.update_weights()
        for a, b in zip(live(layer), live(ref)):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_force_poison_clean_moe_requires_both_pairs(monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    _patch_dist(monkeypatch)
    layer = FusedMoEV4FP4(128, 128, 2, 1, device='cpu')
    calls = []
    monkeypatch.setattr(layer.impl, 'mark_unrepacked', lambda **kw: calls.append(kw), raising=False)
    layer.abort_weight_update(force_poison=True)
    assert layer._aborted_dirty and layer._aborted_gate_up and layer._aborted_down
    assert calls == [dict(gate_up=True, down=True)]
    with pytest.raises(RuntimeError, match='aborted gate_up'):
        layer.update_weights()
    with pytest.raises(RuntimeError, match='aborted'):
        layer(None, None, None)


@pytest.mark.parametrize('source', ['cpu', 'cuda'])
def test_humming_multilayer_host_staging_raw_bytes(monkeypatch, source):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import V4ExpertTPWeights

    if source == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    _patch_dist(monkeypatch, attn_tp=8, moe_tp=8, moe_tp_rank=3)
    monkeypatch.delenv('LMDEPLOY_V41_MOE_STAGE_ON_CPU', raising=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pairs = []
    for _ in range(4):
        pair = V4ExpertTPWeights(4, 128, 2304, 'gate_up', device, 64)
        pair.set_partial_repack_staging(True)
        pair.update(torch.zeros(4, 32, dtype=torch.int32, device=device),
                    torch.zeros(4, 8, dtype=torch.uint8, device=device), repacked=True)
        pairs.append(pair)
    w = torch.randint(0, 256, (2304, 64), device=source, dtype=torch.uint8).view(torch.int8)
    s = torch.randint(0, 256, (2304, 4), device=source, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    if device.type == 'cuda':
        import gc
        gc.collect()
    before = torch.cuda.memory_allocated() if device.type == 'cuda' else 0
    for pair in pairs:
        for eid in range(4):
            for shard in ('gate', 'up'):
                pair.weight_loader(pair.weight, w, eid, shard)
                pair.scale_loader(pair.scale, s, eid, shard)
    if device.type == 'cuda':
        assert torch.cuda.memory_allocated() == before
    for pair in pairs:
        sw, ss = pair.staged_pair(pair.get_dirty_experts())
        assert not sw.is_cuda and not ss.is_cuda
        assert torch.equal(sw[3, :288], w[864:1152].cpu())
        assert torch.equal(ss[0, 320:608].view(torch.uint8), s[864:1152].view(torch.uint8).cpu())
        pair.clear_dirty()
        assert not pair._staged_w and not pair._staged_s


def test_humming_w13_adaptive_block_m_intervals(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe.v41_mxfp4 import (
        HummingIndexedV41MXFP4MoEImpl,
        _tune_humming_indexed_w13_intervals,
    )

    name = 'LMDEPLOY_V41_HUMMING_W13_BM16_MIN_M'
    monkeypatch.delenv(name, raising=False)
    tuning = [[0, 2592, {'block_shape': [8, 128, 128]}],
              [2592, 4096, {'block_shape': [16, 128, 128]}],
              [4096, 8192, {'block_shape': [32, 128, 128]}]]

    def tune(experts=384, gate_up=True, intervals=tuning):
        return _tune_humming_indexed_w13_intervals(intervals, num_experts=experts, is_gate_up=gate_up)

    adjusted = tune()
    select = HummingIndexedV41MXFP4MoEImpl._select_block_m
    assert [(lo, hi) for lo, hi, _ in adjusted] == [(0, 1024), (1024, 4096), (4096, 8192)]
    assert [select(adjusted, m) for m in (1024, 1026, 4096, 4097)] == [8, 16, 16, 32]
    assert tuning[0][1] == tuning[1][0] == 2592
    assert adjusted[0][2] is tuning[0][2] and adjusted[2] is tuning[2]
    assert tune(experts=255) is tuning and tune(gate_up=False) is tuning
    malformed = [tuning[0], [2593, 4096, tuning[1][2]]]
    assert tune(intervals=malformed) is malformed
    monkeypatch.setenv(name, '0')
    assert tune() is tuning
    monkeypatch.setenv(name, 'invalid')
    assert tune() == adjusted
    monkeypatch.setenv(name, '1536')
    assert select(tune(), 1536) == 8 and select(tune(), 1537) == 16


def test_v41_mega_moe_ep_uniform_adaptive_block_m_cpu(monkeypatch):
    """EP-uniform token hint across DP decode, DP prefill, attn_tp split, and
    multi-chunk loops."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega

    assert mega.Sm90V41FP4MegaMoEImpl.requires_dp_equal_rows is False
    fake_group = SimpleNamespace(size=lambda: 8, rank=lambda: 0)
    cfg = mega.V41MegaMoEConfig(5120, 2304, 384, 6, 10.0)
    runner = mega.Sm90V41FP4MegaMoE(
        384, fake_group, cfg, dp_size=8, attn_tp=1, max_decode_width=6, adaptive_decode_block_m=True, provider=object()
    )

    # 1. Under DP > 1 global decode, heterogeneous full-graph ranks (e.g. q_len=6
    # vs dummy q_len=1) and eager-fallback ranks (e.g. ragged AV) must all agree on
    # fixed self.capacity so SM90 MegaMoE TMA BLOCK_M never diverges across ranks.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    for capturing in (False, True):
        monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda c=capturing: c)
        ctx_q6_graph = SimpleNamespace(
            _cudagraph_max_batches=16,
            _cudagraph_max_tokens=96,
            global_is_decoding=lambda: True,
            dp_meta=SimpleNamespace(dp_token_counts=(96, 1, 1, 1, 1, 1, 1, 1)),
        )
        ctx_q1_dummy_graph = SimpleNamespace(
            _cudagraph_max_batches=16,
            _cudagraph_max_tokens=16,
            global_is_decoding=lambda: True,
            dp_meta=SimpleNamespace(dp_token_counts=(96, 1, 1, 1, 1, 1, 1, 1)),
        )
        ctx_ragged_eager = SimpleNamespace(
            global_is_decoding=lambda: True,
            dp_meta=SimpleNamespace(dp_token_counts=(96, 1, 1, 1, 1, 1, 1, 1)),
        )
        assert runner._select_token_hint(96, ctx=ctx_q6_graph) == 384
        assert runner._select_token_hint(1, ctx=ctx_q1_dummy_graph) == 384
        assert runner._select_token_hint(12, ctx=ctx_ragged_eager) == 384

    # Non-decoding graph binding/capture also falls back to capacity safely.
    ctx_nondec = SimpleNamespace(
        _cudagraph_max_batches=4,
        global_is_decoding=lambda: False,
        dp_meta=SimpleNamespace(dp_token_counts=(8, 8, 8, 8, 8, 8, 8, 8)),
    )
    assert runner._select_token_hint(8, ctx=ctx_nondec) == 384

    # Raw CUDA graph capture without CUDASingleGraphRunner metadata falls back to capacity safely.
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    ctx_raw = SimpleNamespace(
        global_is_decoding=lambda: False,
        dp_meta=SimpleNamespace(dp_token_counts=(6, 24, 6, 6, 6, 6, 6, 6)),
    )
    assert runner._select_token_hint(6, ctx=ctx_raw) == 384

    # 2. Eager DP non-decode steps: EP-uniform cdiv(sum(dp_counts), len(dp_counts)) across all ranks.
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    ctx_uneven = SimpleNamespace(
        global_is_decoding=lambda: False,
        dp_meta=SimpleNamespace(dp_token_counts=(280, 24, 24, 24, 24, 24, 24, 24)),
    )
    ctx_even = SimpleNamespace(
        global_is_decoding=lambda: False,
        dp_meta=SimpleNamespace(dp_token_counts=(24, 24, 24, 24, 24, 24, 24, 24)),
    )
    assert runner._select_token_hint(280, ctx=ctx_uneven) == 56
    assert runner._select_token_hint(24, ctx=ctx_uneven) == 56
    assert runner._select_token_hint(24, ctx=ctx_even) == 24

    # DP > 1 with attn_tp > 1 (e.g. DP2+TP4+EP8) adjusts dp_token_counts for attn_tp split/replication.
    runner_dp2_tp4 = mega.Sm90V41FP4MegaMoE(
        384, fake_group, cfg, dp_size=2, attn_tp=4, max_decode_width=6, adaptive_decode_block_m=True, provider=object()
    )
    ctx_dp2_tp4 = SimpleNamespace(
        global_is_decoding=lambda: False,
        dp_meta=SimpleNamespace(dp_token_counts=(64, 2)),
    )
    # dp0: 64 split across 4 -> 64 total; dp1: 2 < 4 replicated across 4 -> 8 total; cdiv(72, 8) = 9.
    assert runner_dp2_tp4._select_token_hint(16, ctx=ctx_dp2_tp4) == 9
    assert runner_dp2_tp4._select_token_hint(2, ctx=ctx_dp2_tp4) == 9

    # 3. TP == EP (dp_size == 1): all ranks run identical batches so adaptive decode hint applies,
    # and kill-switch reverts decode to fixed self.capacity.
    runner_tp8 = mega.Sm90V41FP4MegaMoE(
        384, fake_group, cfg, dp_size=1, attn_tp=8, max_decode_width=6, adaptive_decode_block_m=True, provider=object()
    )
    ctx_tp_dec = SimpleNamespace(global_is_decoding=lambda: True)
    assert runner_tp8._select_token_hint(16, max_rows_ep=16, ctx=ctx_tp_dec) == 16
    runner_tp8_off = mega.Sm90V41FP4MegaMoE(
        384, fake_group, cfg, dp_size=1, attn_tp=8, max_decode_width=6, adaptive_decode_block_m=False, provider=object()
    )
    assert runner_tp8_off._select_token_hint(16, max_rows_ep=16, ctx=ctx_tp_dec) == 384

    # Kill-switch on DP > 1 decode runner reverts non-decode fallback to fixed self.capacity too.
    runner_off = mega.Sm90V41FP4MegaMoE(
        384, fake_group, cfg, dp_size=8, attn_tp=1, max_decode_width=6, adaptive_decode_block_m=False, provider=object()
    )
    assert runner_off._select_token_hint(24, ctx=ctx_even) == 384
    assert runner_off._select_token_hint(24, ctx=ctx_q6_graph) == 384

    # 4. Multi-chunk prefill loop computes EP-uniform per-chunk hints from dp_token_counts.
    seen_hints: list[int] = []
    runner.workspace = SimpleNamespace(num_max_tokens_per_rank=128)
    monkeypatch.setattr(
        runner,
        '_run_chunk',
        lambda h, w, i, l1, l2, *, token_hint, valid_count=None, is_dummy=False: (
            seen_hints.append(token_hint) or torch.zeros_like(h)
        ),
    )
    ctx_multi = SimpleNamespace(
        is_dummy=False,
        moe_valid_token_count=None,
        dp_meta=SimpleNamespace(dp_token_counts=(200, 8, 8, 8, 8, 8, 8, 8)),
    )
    monkeypatch.setattr(mega, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx_multi))
    out = runner.forward(
        torch.zeros((8, 5120), dtype=torch.bfloat16),
        torch.ones((8, 6), dtype=torch.float32),
        torch.zeros((8, 6), dtype=torch.int32),
        (None, None),
        (None, None),
    )
    assert out.shape == (8, 5120)
    # Chunk 0: (128 + 7*8)/8 = 23; Chunk 1: (72 + 0)/8 = 9.
    assert seen_hints == [23, 9]


@pytest.mark.parametrize('tokens', [24, 20, 4])
def test_graph_bind_mega_moe_token_hint_cpu(tokens):
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega
    from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta

    ctx = SimpleNamespace(global_is_decoding=lambda: True, dp_meta=object(), is_dummy=False)
    graph = CUDASingleGraphRunner.__new__(CUDASingleGraphRunner)
    graph.meta = CudaGraphMeta(max_batchs=4, max_tokens=tokens, num_blocks=1, is_decoding=True,
                               device=torch.device('cpu'))
    graph._ctx_mgr = SimpleNamespace(current_context=lambda: ctx)
    graph._moe_valid_token_count = None
    graph.model = SimpleNamespace(fill_buffers_cudagraph=lambda meta, **kw: kw,
                                  update_context_cudagraph=lambda meta, ctx: None)
    graph._bind_inputs(input_ids=torch.zeros(2, dtype=torch.long))
    assert (ctx._cudagraph_max_batches, ctx._cudagraph_max_tokens) == (4, tokens)
    runner = mega.Sm90V41FP4MegaMoE(
        384, SimpleNamespace(size=lambda: 8), mega.V41MegaMoEConfig(5120, 2304, 384, 6, 10.0),
        dp_size=8, max_decode_width=6, adaptive_decode_block_m=True, provider=object())
    # Under DP > 1, different per-rank query widths (tokens=24 vs 20 vs 4) must all
    # resolve to identical EP-uniform capacity so MegaMoE BLOCK_M matches across ranks.
    assert runner._select_token_hint(2, ctx=ctx) == runner.capacity
    ctx.global_is_decoding = lambda: False
    assert runner._select_token_hint(2, ctx=ctx) == runner.capacity


def test_v41_mega_moe_cli_flag_honored_and_constructor_validation_cpu(monkeypatch):
    """Explicit --moe-backend deepgemm_mega_moe triggers explicit validation
    instead of silently downgrading."""
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4

    monkeypatch.delenv('LMDEPLOY_V41_MOE_BACKEND', raising=False)
    monkeypatch.setattr(envs, 'v41_moe_backend', 'auto')

    # Constructor and factory reject dp_size < 1 or attn_tp < 1 instead of silently clamping.
    fake_group = SimpleNamespace(size=lambda: 8, rank=lambda: 0)
    cfg = mega.V41MegaMoEConfig(5120, 2304, 384, 6, 10.0)
    with pytest.raises(ValueError, match='dp_size >= 1'):
        mega.Sm90V41FP4MegaMoE(128, fake_group, cfg, dp_size=0, attn_tp=1, provider=object())
    with pytest.raises(ValueError, match='attn_tp >= 1'):
        mega.Sm90V41FP4MegaMoE(128, fake_group, cfg, dp_size=1, attn_tp=0, provider=object())
    with pytest.raises(ValueError, match='dp_size >= 1'):
        mega.build_v41_sm90_mega_moe_impl(
            ep_size=8, ep_group=fake_group, dist_config=SimpleNamespace(dp=0, attn_tp=1),
            top_k=6, num_experts=384, hidden_dim=5120, ffn_dim=2304, expert_offset=0,
        )
    with pytest.raises(ValueError, match='attn_tp >= 1'):
        mega.build_v41_sm90_mega_moe_impl(
            ep_size=8, ep_group=fake_group, dist_config=SimpleNamespace(dp=1, attn_tp=-1),
            top_k=6, num_experts=384, hidden_dim=5120, ffn_dim=2304, expert_offset=0,
        )

    # Wire EP8 DP8 topology on meta device with build_ctx.moe_backend='deepgemm_mega_moe'.
    _patch_dist(monkeypatch, dp=8, ep=8, ep_rank=0, attn_tp=1, moe_tp=1)
    monkeypatch.setattr(mega, '_is_valid_ep_group', lambda grp, ep: grp is not None and ep == 8)

    def _set_build_ctx(*, moe_backend='deepgemm_mega_moe', enable_deterministic=False):
        bctx = SimpleNamespace(
            moe_backend=moe_backend,
            enable_deterministic=enable_deterministic,
            deep_ep_max_tokens_per_rank=128,
            max_prefill_token_num=4096,
            num_spec_tokens=0,
        )
        monkeypatch.setattr(nn_v4, 'get_build_model_context', lambda: bctx)

    # 1. Missing deep_gemm_mega provider MUST raise RuntimeError loudly (not fall back to auto/Triton).
    _set_build_ctx(moe_backend='deepgemm_mega_moe')
    monkeypatch.setattr(mega, '_is_sm90_device', lambda dev=None: True)
    monkeypatch.setattr(mega, 'is_v41_mega_moe_available', lambda: False)
    with pytest.raises(RuntimeError, match='deep_gemm_mega'):
        nn_v4.FusedMoEV4FP4(5120, 2304, 384, 6, swiglu_limit=10.0, device='meta', enable_v41_mxfp4=True)

    # 2. Non-SM90 GPU with explicit CLI flag MUST raise RuntimeError loudly.
    monkeypatch.setattr(mega, 'is_v41_mega_moe_available', lambda: True)
    monkeypatch.setattr(mega, '_is_sm90_device', lambda dev=None: False)
    with pytest.raises(RuntimeError, match='SM90'):
        nn_v4.FusedMoEV4FP4(5120, 2304, 384, 6, swiglu_limit=10.0, device='meta', enable_v41_mxfp4=True)

    # 3. Conflicting CLI deepgemm_mega_moe + explicit non-auto env MUST raise ValueError.
    monkeypatch.setattr(mega, '_is_sm90_device', lambda dev=None: True)
    monkeypatch.setenv('LMDEPLOY_V41_MOE_BACKEND', 'triton')
    with pytest.raises(ValueError, match='Conflicting MoE backend'):
        nn_v4.FusedMoEV4FP4(5120, 2304, 384, 6, swiglu_limit=10.0, device='meta', enable_v41_mxfp4=True)
    monkeypatch.delenv('LMDEPLOY_V41_MOE_BACKEND', raising=False)

    # 4. Valid provider + SM90 + topology honors --moe-backend deepgemm_mega_moe and builds MegaMoE.
    sentinel_impl = SimpleNamespace(requires_ep_all_reduce=False)
    build_calls: list[dict] = []

    def _fake_build_mega(**kw):
        build_calls.append(kw)
        return sentinel_impl

    monkeypatch.setattr(mega, 'build_v41_sm90_mega_moe_impl', _fake_build_mega)
    layer = nn_v4.FusedMoEV4FP4(5120, 2304, 384, 6, swiglu_limit=10.0, device='meta', enable_v41_mxfp4=True)
    assert layer.impl is sentinel_impl
    assert len(build_calls) == 1

    # 5. moe_backend='deepgemm_mega_moe' with ep_size=1 raises ValueError loudly.
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1)
    with pytest.raises(ValueError, match='ep_size=1'):
        nn_v4.FusedMoEV4FP4(5120, 2304, 384, 6, swiglu_limit=10.0, device='meta', enable_v41_mxfp4=True)

    # 6. moe_backend='default' defers to auto and falls back cleanly when provider is unavailable.
    _patch_dist(monkeypatch, dp=8, ep=8, ep_rank=0, attn_tp=1, moe_tp=1)
    _set_build_ctx(moe_backend='default')
    monkeypatch.setattr(mega, 'is_v41_mega_moe_available', lambda: False)
    fallback_impl = SimpleNamespace(requires_ep_all_reduce=False)
    monkeypatch.setattr(nn_v4, 'get_backend', lambda: SimpleNamespace(build_op=lambda spec, **kw: fallback_impl))
    layer_auto = nn_v4.FusedMoEV4FP4(5120, 2304, 384, 6, swiglu_limit=10.0, device='meta', enable_v41_mxfp4=True)
    assert layer_auto.impl is fallback_impl


@pytest.mark.parametrize('backend, rows', [('mega', 6), ('equal', 128), ('default', 128)])
def test_v41_moe_dp_replay_padding_cpu(monkeypatch, backend, rows):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.moe.v41_mega_moe_fp4 import Sm90V41FP4MegaMoEImpl
    from lmdeploy.pytorch.models.deepseek_v41 import model

    class Experts:
        def __call__(self, x, weights, ids):
            assert x.size(0) == weights.size(0) == ids.size(0) == rows
            assert (ids[6:] == -1).all() and (weights[6:] == 0).all()
            return x

    experts = Experts()
    if backend == 'mega':
        experts.impl = Sm90V41FP4MegaMoEImpl.__new__(Sm90V41FP4MegaMoEImpl)
    elif backend == 'equal':
        experts.impl = SimpleNamespace(requires_dp_equal_rows=True)
    dist = SimpleNamespace(dp=8, ep=8, moe_tp=1)
    ctx = SimpleNamespace(dp_meta=SimpleNamespace(dp_post_cut_num_tokens=6, replay_max_tokens=128))
    monkeypatch.setattr(model_inputs, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    monkeypatch.setattr(model, 'get_dist_manager', lambda: SimpleNamespace(current_config=lambda: dist))
    monkeypatch.setattr(model, 'get_tp_world_rank', lambda _: (1, 0))
    monkeypatch.setattr(model, 'FusedMoEV4FP4', lambda *a, **kw: experts)
    monkeypatch.setattr(model, 'V41SharedExpert', lambda *a, **kw: torch.zeros_like)
    monkeypatch.setattr(model, 'V41Gate', lambda *a, **kw: lambda x, *a, **kw: (
        x.new_ones((6, 1)), torch.zeros((6, 1), dtype=kw['ids_dtype'])))
    args = SimpleNamespace(dim=4, moe_inter_dim=8, n_routed_experts=8, n_activated_experts=1, swiglu_limit=10)
    moe = model.V41MoE(None, 20, args, torch.float32, 'cpu')
    x = torch.randn(1, 6, 4)
    torch.testing.assert_close(moe(x), x)


@pytest.mark.parametrize('rows, valid, expected', [(1, 0, [0, None, None]), (7, 5, [4, 1, None]), (7, 7, [4, 3, None])])
def test_mega_moe_chunk_local_valid_count_cpu(monkeypatch, rows, valid, expected):
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega

    ctx = SimpleNamespace(is_dummy=False, moe_valid_token_count=torch.tensor(valid, dtype=torch.int32),
                          dp_meta=SimpleNamespace(dp_token_counts=(rows, 9)))
    monkeypatch.setattr(mega, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    seen = []

    def chunk(hidden, *args, valid_count, is_dummy, **kwargs):
        assert is_dummy == (hidden.size(0) == 0)
        seen.append(valid_count)
        return hidden

    runner = SimpleNamespace(workspace=SimpleNamespace(num_max_tokens_per_rank=4), dp_size=2, attn_tp=1,
                             prefill_runner=None, hidden_size=8, _run_chunk=chunk)
    mega.Sm90V41FP4MegaMoE.forward(runner, torch.zeros(rows, 8), torch.ones(rows, 1),
                                   torch.zeros(rows, 1, dtype=torch.int32), None, None)
    assert [None if v is None else int(v.item()) for v in seen] == expected
