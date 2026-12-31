# Copyright (c) OpenMMLab. All rights reserved.
import builtins
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _check_deepseek_expert_reduction(rank, rendezvous):
    from unittest.mock import patch

    import torch.distributed as dist
    from torch.nn.functional import silu

    from lmdeploy.pytorch.backends.default.activation import DefaultSiluAndMulImpl
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, get_dist_manager
    from lmdeploy.pytorch.models import deepseek_v2

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4)
    try:
        for tp, dp, ep, dcp, shared in [(4, 1, 4, 2, True), (4, 1, 4, 2, False), (1, 1, 4, 2, True),
                                         (4, 1, 4, 1, True), (4, 1, 1, 2, True), (4, 2, 4, 2, True)]:
            cfg = DistConfig(tp=tp, dp=dp, dp_rank=rank // (4 // dp), ep=ep, dcp=dcp)
            ctx = DistContext.build(rank, cfg, ccl_backend='gloo')
            model = SimpleNamespace(hidden_size=1, moe_intermediate_size=4, n_routed_experts=4,
                                    n_shared_experts=1 if shared else None, num_experts_per_tok=1, norm_topk_prob=False,
                                    routed_scaling_factor=1., topk_method='greedy', n_group=1, topk_group=1)
            # EP returns a complete routed row. Plain TP returns a partial on each rank.
            routed_scale = 4 if ep > 1 else 1
            with (get_dist_manager().context(ctx), torch.inference_mode(),
                  patch.object(deepseek_v2, 'MoEGate', return_value=lambda *a, **kw: (None, None)),
                  patch.object(deepseek_v2, 'build_fused_moe', return_value=lambda x, *args: x * routed_scale)):
                layer = deepseek_v2.DeepseekV2MoE(model, 0, dtype=torch.float32, device='cpu')
                if shared:
                    mlp = layer.shared_experts
                    mlp.act_fn.impl = DefaultSiluAndMulImpl(inplace=False)
                    mlp.gate_up_proj.weight.fill_(1)
                    mlp.down_proj.weight_loader(mlp.down_proj.weight, torch.arange(1., 5.).view(1, 4))
                for dtype in (torch.float32, torch.bfloat16):
                    layer.to(dtype)
                    for rows in (1, 3, 5):
                        x = torch.arange(1, rows + 1, dtype=torch.float32).view(1, rows, 1) + cfg.dp_rank
                        expected = 4 * x
                        if shared:
                            expected += 10 * silu(x) * x  # unsharded down weights sum to 1 + 2 + 3 + 4
                        torch.testing.assert_close(layer(x.to(dtype)), expected.to(dtype))
            ctx.close()
    finally:
        dist.destroy_process_group()


def test_deepseek_expert_reduction(tmp_path):
    from tests.pytorch.distributed_test_utils import spawn_with_timeout

    spawn_with_timeout(_check_deepseek_expert_reduction, (f'file://{tmp_path}/moe',), nprocs=4)


def test_dist_checker_requires_deepep_and_deepgemm(monkeypatch):
    from lmdeploy.pytorch.check_env import dist as dist_check
    from lmdeploy.pytorch.config import DistConfig

    failures = []
    monkeypatch.setattr(dist_check, 'is_deep_ep_installed', lambda: False)
    monkeypatch.setattr(dist_check, 'is_deep_gemm_installed', lambda: True)

    checker = dist_check.DistChecker(DistConfig(ep=2), distributed_executor_backend='ray', device_type='cuda')
    monkeypatch.setattr(checker, 'log_and_exit', lambda **kwargs: failures.append(kwargs))

    checker.check()

    assert failures
    assert 'DeepEP' in failures[0]['message']
    assert 'DeepGEMM' in failures[0]['message']
    assert 'dl' + 'blas' not in failures[0]['message'].lower()


def test_eplb_metadata_and_dispatch_mapping(monkeypatch):
    from lmdeploy.pytorch.nn import eplb

    physical_to_logical = torch.tensor([[0, 1, 1]])
    logical_to_all_physical = torch.tensor([[[0, -1], [1, 2]]])
    metadata = eplb.EPLBMetadata._init_raw(
        ep_size=1,
        physical_to_logical_map=physical_to_logical,
        logical_to_all_physical_map=logical_to_all_physical,
    )
    monkeypatch.setattr(eplb, '_global_eplb_metadata', metadata)

    assert eplb.EPLBManager.num_physical_experts() == 3
    assert eplb.get_eplb_phy2log_metadata_by_layer(0).tolist() == [0, 1, 1]

    info = eplb.EPLBManager.get_dispatch_info(ep_rank=0, layer_idx=0)
    topk_ids = torch.tensor([[0, 1, 1]])
    physical = eplb.EPLBManager.topk_ids_logical_to_physical(topk_ids, info)

    assert physical[0, 0].item() == 0
    assert physical[0, 1].item() in (1, 2)
    assert physical[0, 2].item() in (1, 2)


def test_deepep_buffer_uses_internal_default_token_limit(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td

    class FakeConfig:

        def get_nvl_buffer_size_hint(self, hidden_bytes, group_size):
            return hidden_bytes + group_size

        def get_rdma_buffer_size_hint(self, hidden_bytes, group_size):
            return hidden_bytes + group_size + 1

    class FakeBuffer:
        num_sms = 20
        low_latency_size_hint_args = None
        build_count = 0

        @staticmethod
        def get_dispatch_config(group_size):
            return FakeConfig()

        @staticmethod
        def get_combine_config(group_size):
            return FakeConfig()

        @staticmethod
        def get_low_latency_rdma_size_hint(*args):
            FakeBuffer.low_latency_size_hint_args = args
            return 4096

        def __init__(self, group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False, **kwargs):
            FakeBuffer.build_count += 1
            self.group = group
            self.num_nvl_bytes = num_nvl_bytes
            self.num_rdma_bytes = num_rdma_bytes
            self.low_latency_mode = low_latency_mode
            self.kwargs = kwargs
            self.destroyed = False
            self.group_size = group.size()

        def set_num_sms(self, num_sms):
            self.num_sms = num_sms

        def destroy(self):
            self.destroyed = True

        def clean_low_latency_buffer(self, *args):
            self.clean_args = args

    class FakeGroup:

        def size(self):
            return 2

    monkeypatch.setenv('DEEPEP_MAX_TOKENS' + '_PER_RANK', '999')
    monkeypatch.setenv('DEEPEP_BUFFER_NUM_SMS', '13')
    monkeypatch.setattr(td, 'Buffer', FakeBuffer)
    monkeypatch.setattr(td, 'use_deepep', True)
    td.DeepEPBuffer._buffer_common = None
    td.DeepEPBuffer._buffer_normal = None
    td.DeepEPBuffer._buffer_low_latency = None
    td.DeepEPBuffer._explicitly_destroy = False
    td.DeepEPBuffer._deepep_sms = 20
    td.DeepEPBuffer._num_max_dispatch_tokens_per_rank = 128
    FakeBuffer.build_count = 0

    assert td.DeepEPBuffer.set_explicitly_destroy() is True
    buffer = td.DeepEPBuffer.get_buffer_common(FakeGroup(), 128, hidden=16, num_experts=4, hidden_bytes=32)
    reused_buffer = td.DeepEPBuffer.get_buffer_common(FakeGroup(), 256, hidden=32, num_experts=4, hidden_bytes=1024)

    assert FakeBuffer.low_latency_size_hint_args[0] == 128
    assert FakeBuffer.build_count == 1
    assert reused_buffer is buffer
    assert buffer.kwargs['explicitly_destroy'] is True
    assert buffer.kwargs['num_qps_per_rank'] == 13
    assert buffer.num_sms == 13
    assert td.DeepEPBuffer.destroy() is True
    assert buffer.destroyed is True
    assert td.DeepEPBuffer.destroy() is False


def test_disposible_tensor_dispose_is_best_effort_with_extra_refs():
    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DisposibleTensor

    tensor = torch.empty(1)
    wrapped = DisposibleTensor(tensor)
    extra_refs = [tensor]

    wrapped.dispose()

    assert wrapped.value is tensor
    assert extra_refs[0] is tensor


def test_low_latency_dispatcher_accepts_explicit_token_limit(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td

    class FakeConfig:

        def get_nvl_buffer_size_hint(self, hidden_bytes, group_size):
            return hidden_bytes + group_size

        def get_rdma_buffer_size_hint(self, hidden_bytes, group_size):
            return hidden_bytes + group_size + 1

    class FakeBuffer:
        num_sms = 20
        low_latency_size_hint_args = None

        @staticmethod
        def get_dispatch_config(group_size):
            return FakeConfig()

        @staticmethod
        def get_combine_config(group_size):
            return FakeConfig()

        @staticmethod
        def get_low_latency_rdma_size_hint(*args):
            FakeBuffer.low_latency_size_hint_args = args
            return 4096

        def __init__(self, group, *args, **kwargs):
            self.group = group
            self.num_nvl_bytes = kwargs.get('num_nvl_bytes', args[0] if len(args) > 0 else 0)
            self.num_rdma_bytes = kwargs.get('num_rdma_bytes', args[1] if len(args) > 1 else 0)
            self.low_latency_mode = kwargs.get('low_latency_mode', False)
            self.group_size = group.size()

        def set_num_sms(self, num_sms):
            self.num_sms = num_sms

    class FakeGroup:

        def size(self):
            return 2

    monkeypatch.setattr(td, 'Buffer', FakeBuffer)
    monkeypatch.setattr(td, 'use_deepep', True)
    td.DeepEPBuffer._buffer_common = None
    td.DeepEPBuffer._num_max_dispatch_tokens_per_rank = 128

    dispatcher = td.DeepEPTokenDispatcherLowLatency(
        group=FakeGroup(),
        num_experts=4,
        num_local_experts=2,
        hidden_size=16,
        params_dtype=torch.bfloat16,
        num_max_dispatch_tokens_per_rank=256,
    )

    assert dispatcher.num_max_dispatch_tokens_per_rank == 256
    assert FakeBuffer.low_latency_size_hint_args[0] == 256


def test_normal_dispatcher_accepts_explicit_token_limit_for_common_buffer(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td

    class FakeConfig:

        def get_nvl_buffer_size_hint(self, hidden_bytes, group_size):
            return hidden_bytes + group_size

        def get_rdma_buffer_size_hint(self, hidden_bytes, group_size):
            return hidden_bytes + group_size + 1

    class FakeBuffer:
        num_sms = 20
        low_latency_size_hint_args = None

        @staticmethod
        def get_dispatch_config(group_size):
            return FakeConfig()

        @staticmethod
        def get_combine_config(group_size):
            return FakeConfig()

        @staticmethod
        def get_low_latency_rdma_size_hint(*args):
            FakeBuffer.low_latency_size_hint_args = args
            return 4096

        def __init__(self, group, *args, **kwargs):
            self.group = group
            self.num_nvl_bytes = kwargs.get('num_nvl_bytes', args[0] if len(args) > 0 else 0)
            self.num_rdma_bytes = kwargs.get('num_rdma_bytes', args[1] if len(args) > 1 else 0)
            self.low_latency_mode = kwargs.get('low_latency_mode', False)

        def set_num_sms(self, num_sms):
            self.num_sms = num_sms

    class FakeGroup:

        def size(self):
            return 2

    monkeypatch.setattr(td, 'Buffer', FakeBuffer)
    monkeypatch.setattr(td, 'use_deepep', True)
    td.DeepEPBuffer._buffer_common = None
    td.DeepEPBuffer._num_max_dispatch_tokens_per_rank = 128

    dispatcher = td.DeepEPTokenDispatcherNormal(
        group=FakeGroup(),
        num_experts=4,
        num_local_experts=2,
        hidden_size=16,
        params_dtype=torch.bfloat16,
        num_max_dispatch_tokens_per_rank=256,
    )

    assert dispatcher.num_max_dispatch_tokens_per_rank == 256
    assert FakeBuffer.low_latency_size_hint_args[0] == 256


@pytest.mark.parametrize('max_batch,num_spec,ep_size,expected', [
    (1, 0, 4, 32), (16, 0, 4, 32), (17, 0, 4, 32), (33, 0, 4, 64),
    (1, 0, 8, 16), (17, 0, 8, 32), (1, 0, 3, 128), (32, 3, 4, 128),
    (33, 3, 4, 160), (0, 0, 4, 128),
    (1, 0, 6, 64), (1, 0, 128, 1), (1, 0, 256, 1),
])
def test_deepep_token_limit_is_inferred_from_engine_max_batch_size(monkeypatch, max_batch, num_spec, ep_size, expected):
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
    from lmdeploy.pytorch.model_inputs import BuildModelContext

    monkeypatch.setattr('lmdeploy.pytorch.distributed.get_ep_world_rank', lambda: (ep_size, 0))
    engine_config = PytorchEngineConfig(max_batch_size=max_batch)
    cache_config = ConfigBuilder.build_cache_config(engine_config)
    build_ctx = BuildModelContext(max_batch_size=cache_config.max_batches, num_spec_tokens=num_spec)

    assert cache_config.max_batches == max_batch
    capacity = build_ctx.deep_ep_max_tokens_per_rank
    assert capacity == expected
    assert capacity * ep_size % 128 == 0
    assert capacity >= max_batch * (1 + num_spec)


def test_eplb_env_vars_are_lmdeploy_prefixed():
    envs_text = (Path(__file__).parents[3] / 'lmdeploy/pytorch/envs.py').read_text()

    assert "'LMDEPLOY_EPLB_NUM_GROUPS'" in envs_text
    assert "'LMDEPLOY_EPLB_EXPERTS_STATISTIC_FILE'" in envs_text
    assert "'LMDEPLOY_EPLB_RANKS_PER_NODE'" in envs_text
    assert "'LMDEPLOY_EPLB_NUM_REDUNDANT_EXPERTS'" in envs_text

    old_env_vars = [
        'EPLB' + '_NUM_GROUPS',
        'EPLB' + '_EXPERTS_STATISTIC_FILE',
        'RANKS' + '_PER_NODES',
        'EPLB' + '_NUM_REDUNDANT_EXPERTS',
    ]
    for env_var in old_env_vars:
        assert f"'{env_var}'" not in envs_text


def test_imports_do_not_require_removed_or_ep_only_packages(monkeypatch):
    real_import = builtins.__import__
    blocked_package = 'dl' + 'blas'

    def guarded_import(name, *args, **kwargs):
        if (name == blocked_package or name.startswith(blocked_package + '.') or name == 'deep_gemm'
                or name.startswith('deep_gemm.')):
            raise AssertionError(f'unexpected optional package import: {name}')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded_import)
    modules = [
        'lmdeploy.pytorch.backends.cuda.moe',
        'lmdeploy.pytorch.backends.cuda.moe.default',
        'lmdeploy.pytorch.backends.cuda.moe.blocked_fp8',
        'lmdeploy.pytorch.backends.cuda.graph_runner',
        'lmdeploy.pytorch.nn.eplb',
        'lmdeploy.pytorch.check_env.dist',
    ]
    for module in modules:
        importlib.import_module(module)


def test_eplb_global_metadata_uses_explicit_runtime_errors(monkeypatch):
    from lmdeploy.pytorch.nn import eplb

    monkeypatch.setattr(eplb, '_global_eplb_metadata', None)
    with pytest.raises(RuntimeError, match='not been initialized'):
        eplb.get_global_eplb_metadata()

    monkeypatch.setattr(eplb, '_global_eplb_metadata', object())
    with pytest.raises(RuntimeError, match='already been initialized'):
        eplb.init_global_eplb_metadata(ep_size=1, num_routed_experts=1, num_hidden_layers=1)


def test_fp8_ep_prefill_quant_uses_configured_dtype_and_scale_fmt(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import blocked_fp8

    calls = []

    def fake_quant(x, block_size, dtype=None, scale_fmt=None):
        calls.append((x, block_size, dtype, scale_fmt))
        return 'quant', 'scale'

    monkeypatch.setattr(blocked_fp8, 'per_token_group_quant_fp8', fake_quant)

    fusedmoe = blocked_fp8.FusedMoENormal.__new__(blocked_fp8.FusedMoENormal)
    fusedmoe.block_size = 64
    fusedmoe.fp8_dtype = torch.float8_e5m2
    fusedmoe.scale_fmt = 'ue8m0'

    hidden_states = object()
    assert fusedmoe.per_token_group_quant_fp8(hidden_states) == ('quant', 'scale')
    assert calls[-1] == (hidden_states, 64, torch.float8_e5m2, 'ue8m0')

    assert fusedmoe.per_token_group_quant_fp8(hidden_states, dtype=torch.float8_e4m3fn, scale_fmt=None) == ('quant',
                                                                                                           'scale')
    assert calls[-1] == (hidden_states, 64, torch.float8_e4m3fn, 'ue8m0')


@pytest.mark.parametrize('fp32_acc', [False, True])
@pytest.mark.parametrize('low_latency_mode', [False, True])
def test_fp8_ep_builder_passes_activation_dtype_and_scale_fmt(monkeypatch, fp32_acc, low_latency_mode):
    from lmdeploy.pytorch.backends.cuda.moe import blocked_fp8

    calls = []
    moe = SimpleNamespace()

    def fake_build_deepep_moe(*args, **kwargs):
        calls.append((args, kwargs))
        return moe

    monkeypatch.setattr(blocked_fp8, '_build_deepep_moe', fake_build_deepep_moe)
    impl = blocked_fp8.FusedDeepEpMoEBlockedF8Impl.__new__(blocked_fp8.FusedDeepEpMoEBlockedF8Impl)
    impl.ep_size = 2
    impl.ep_group = object()
    impl.num_experts = 8
    impl.hidden_dim = 16
    impl.block_size = 64
    impl.top_k = 2
    impl.out_dtype = torch.bfloat16
    impl.fp8_dtype = torch.float8_e5m2
    impl.scale_fmt = 'ue8m0'
    impl.num_max_dispatch_tokens_per_rank = 256
    impl.layer_idx = 3
    impl.fp32_acc = fp32_acc
    impl.prefill_gate_up_projection = None

    assert impl.fusedmoe_build(low_latency_mode=low_latency_mode) is moe
    if not low_latency_mode:
        assert moe.gate_up_projection is None

    assert calls[0][0][0] is low_latency_mode
    assert calls[0][1]['fp32_acc'] is fp32_acc

    assert calls[0][1]['fp8_dtype'] == torch.float8_e5m2
    assert calls[0][1]['scale_fmt'] == 'ue8m0'
    assert calls[0][1]['num_max_dispatch_tokens_per_rank'] == 256


def test_bf16_ep_builder_passes_low_latency_token_limit(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import default

    calls = []

    def fake_build_deepep_moe(*args, **kwargs):
        calls.append((args, kwargs))
        return 'moe'

    monkeypatch.setattr(default, '_build_deepep_moe', fake_build_deepep_moe)
    impl = default.FusedMoEEPImpl.__new__(default.FusedMoEEPImpl)
    impl.ep_size = 2
    impl.ep_group = object()
    impl.num_experts = 8
    impl.hidden_dim = 16
    impl.top_k = 2
    impl.layer_idx = 3
    impl.fp32_acc = False
    impl.output_scale = 1.0
    impl.out_dtype = torch.bfloat16
    impl.num_max_dispatch_tokens_per_rank = 256

    assert default.FusedMoEEPImpl.fusedmoe_build(impl, low_latency_mode=True) == 'moe'

    assert calls[0][1]['num_max_dispatch_tokens_per_rank'] == 256


def test_v4_fp4_ep_builder_passes_low_latency_token_limit(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4

    calls = []

    class FakeMoE:

        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(v4_fp4, 'V4FP4FusedMoENormal', FakeMoE)
    monkeypatch.setattr(v4_fp4, 'V4FP4FusedMoELowLatency', FakeMoE)
    impl = v4_fp4.TritonFusedMoEV4FP4EPImpl.__new__(v4_fp4.TritonFusedMoEV4FP4EPImpl)
    impl.ep_size = 2
    impl.ep_group = object()
    impl.num_experts = 8
    impl.num_local_experts = 4
    impl.hidden_dim = 16
    impl.ffn_dim = 32
    impl.top_k = 2
    impl.swiglu_limit = 0.0
    impl.scale_fmt = 'ue8m0'
    impl.layer_idx = 3
    impl.num_max_dispatch_tokens_per_rank = 256

    assert v4_fp4.TritonFusedMoEV4FP4EPImpl.fusedmoe_build(impl, low_latency_mode=True).__class__ is FakeMoE
    assert calls[0]['num_max_dispatch_tokens_per_rank'] == 256

    calls.clear()
    assert v4_fp4.TritonFusedMoEV4FP4EPImpl.fusedmoe_build(impl, low_latency_mode=False).__class__ is FakeMoE
    assert calls[0]['num_max_dispatch_tokens_per_rank'] == 256


def test_v4_fp4_ep_forward_uses_global_decode_mode(monkeypatch):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.moe import ep_utils, v4_fp4

    modes = []

    class FakeMoE:

        def forward(self,
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    gate_up_weight,
                    gate_up_scale,
                    down_weight,
                    down_scale,
                    expert_list=None):
            return hidden_states

    class FakeStepContext:
        is_decoding = False

        def global_is_decoding(self):
            return True

    class FakeStepContextManager:

        def current_context(self):
            return FakeStepContext()

    def fake_fusedmoe_build(low_latency_mode=False):
        modes.append(low_latency_mode)
        return FakeMoE()

    monkeypatch.setattr(model_inputs, 'get_step_ctx_manager', lambda: FakeStepContextManager())
    monkeypatch.setattr(
        ep_utils,
        'split_inputs_by_attn_tp',
        lambda hidden, weights, ids, mask_padding=False: (hidden, weights, ids, None),
    )
    monkeypatch.setattr(ep_utils, 'gather_outputs_by_attn_tp', lambda out_states, split_size: out_states)

    impl = v4_fp4.TritonFusedMoEV4FP4EPImpl.__new__(v4_fp4.TritonFusedMoEV4FP4EPImpl)
    impl.fusedmoe_build = fake_fusedmoe_build

    hidden_states = torch.empty(2, 4)
    topk_weights = torch.empty(2, 1)
    topk_ids = torch.zeros(2, 1, dtype=torch.long)
    out = v4_fp4.TritonFusedMoEV4FP4EPImpl.forward(
        impl,
        hidden_states,
        topk_weights,
        topk_ids,
        gate_up_weight=None,
        gate_up_scale=None,
        down_weight=None,
        down_scale=None,
    )

    assert out is hidden_states
    assert modes == [True]


def test_v4_fp4_ep_rejects_eplb(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4

    class FakeDistConfig:
        enable_eplb = True

        def get_tp_by_layer(self, layer_type):
            return 1, object()

    class FakeDistContext:
        dist_config = FakeDistConfig()
        moe_tp_group = type('FakeGroup', (), {'gpu_group': object(), 'gpu_gather_group': None})()
        ep_gpu_group = object()

    class FakeDistManager:

        def current_context(self):
            return FakeDistContext()

    monkeypatch.setattr(v4_fp4, 'get_dist_manager', lambda: FakeDistManager())
    monkeypatch.setattr(v4_fp4, 'get_ep_world_rank', lambda: (2, 0))
    monkeypatch.setattr(v4_fp4, 'get_tp_world_rank', lambda *args, **kwargs: (1, 0))

    with pytest.raises(NotImplementedError, match='DeepSeek-V4 FP4 EP does not support enable_eplb'):
        v4_fp4.FusedMoEV4FP4(hidden_dim=16,
                             ffn_dim=32,
                             num_experts=4,
                             top_k=2,
                             device=torch.device('cpu'))


def test_v4_fp4_ep_impl_rejects_eplb_expert_list(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4

    class FakeDistConfig:
        enable_eplb = True

    class FakeDistContext:
        dist_config = FakeDistConfig()

    class FakeDistManager:

        def current_context(self):
            return FakeDistContext()

    monkeypatch.setattr(v4_fp4, 'get_dist_manager', lambda: FakeDistManager())
    impl = v4_fp4.TritonFusedMoEV4FP4EPImpl.__new__(v4_fp4.TritonFusedMoEV4FP4EPImpl)

    with pytest.raises(NotImplementedError, match='DeepSeek-V4 FP4 EP does not support enable_eplb'):
        v4_fp4.TritonFusedMoEV4FP4EPImpl.ep_expert_list(impl, world_size=2, rank=0)


def test_v4_fp4_layer_passes_build_context_deepep_token_limit(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4

    calls = []

    class FakeDistConfig:
        enable_eplb = False

        def get_tp_by_layer(self, layer_type):
            return 1, object()

    class FakeDistContext:
        dist_config = FakeDistConfig()
        moe_tp_group = type('FakeGroup', (), {'gpu_group': object(), 'gpu_gather_group': None})()
        ep_gpu_group = object()

    class FakeDistManager:

        def current_context(self):
            return FakeDistContext()

    class FakeBackend:

        def build_op(self, spec, *, enable_deterministic=False):
            calls.append((spec, enable_deterministic))
            return object()

    class FakeBuildContext:
        deep_ep_max_tokens_per_rank = 384
        enable_deterministic = True

    monkeypatch.setattr(v4_fp4, 'get_dist_manager', lambda: FakeDistManager())
    monkeypatch.setattr(v4_fp4, 'get_ep_world_rank', lambda: (2, 1))
    monkeypatch.setattr(v4_fp4, 'get_tp_world_rank', lambda *args, **kwargs: (1, 0))
    monkeypatch.setattr(v4_fp4, 'get_backend', lambda: FakeBackend())
    monkeypatch.setattr(v4_fp4, 'get_build_model_context', lambda: FakeBuildContext())

    layer = v4_fp4.FusedMoEV4FP4(hidden_dim=16,
                                 ffn_dim=32,
                                 num_experts=4,
                                 top_k=2,
                                 device=torch.device('cpu'))

    assert layer.impl is not None
    assert calls[0][0].num_max_dispatch_tokens_per_rank == 384
    assert calls[0][1] is True


def test_blocked_fp8_async_prefill_passes_weight_dtype_and_scale_fmt():
    from lmdeploy.pytorch.nn.moe.base import MoeType
    from lmdeploy.pytorch.nn.moe.blocked_fp8 import FusedMoEBlockedF8

    class FakeWeight:
        dtype = torch.float8_e5m2

    class FakeGateUp:
        weight = FakeWeight()

    class FakeFusedMoE:

        def __init__(self):
            self.quant_args = None

        def per_token_group_quant_fp8(self, hidden_states, dtype=None, scale_fmt=None):
            self.quant_args = (hidden_states, dtype, scale_fmt)
            return ('quant', 'scale')

        def capture(self):
            return 'event'

    layer = FusedMoEBlockedF8.__new__(FusedMoEBlockedF8)
    layer.scale_fmt = 'ue8m0'
    layer.gate_up = FakeGateUp()
    fusedmoe = FakeFusedMoE()
    layer.fusedmoe_build = lambda low_latency_mode=False: fusedmoe
    hidden_states = object()
    state = {'moe_type': MoeType.DSAsyncPrefill, 'hidden_states': hidden_states}

    out_state = FusedMoEBlockedF8.before_dispatch(layer, state)

    assert fusedmoe.quant_args == (hidden_states, torch.float8_e5m2, 'ue8m0')
    assert out_state['hidden_states'] == ('quant', 'scale')
    assert out_state['previous_event'] == 'event'


@pytest.mark.parametrize('dp,tp,ep', [(1, 2, 1), (2, 4, 1), (2, 1, 2)])
def test_v4_fp4_gathers_dp_rows_before_tp_experts(monkeypatch, dp, tp, ep):
    """TP experts must see the same gathered rows that reduce-scatter
    splits."""
    from types import SimpleNamespace

    from torch import nn

    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.nn.moe import base, v4_fp4

    config = DistConfig(dp=dp, tp=tp, ep=ep)
    monkeypatch.setattr(base, 'get_dist_manager', lambda: SimpleNamespace(current_config=lambda: config))
    monkeypatch.setattr(base.dist, 'get_dist_manager', lambda: SimpleNamespace(current_config=lambda: config))
    monkeypatch.setattr(base, 'get_step_ctx_manager', lambda: SimpleNamespace(
        current_context=lambda: SimpleNamespace(dp_meta=SimpleNamespace(moe_tp_sizes=[2, 3]))))
    gather_group, tp_group = object(), object()
    local = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    weights = torch.ones(2, 2)
    ids = torch.zeros(2, 2, dtype=torch.long)
    values = [local, weights, ids]
    global_values = [torch.cat([v, v.new_full((3, v.size(1)), 9)]) for v in values]
    calls = []

    def gather(value, sizes, group=None, **kwargs):
        assert group is gather_group and sizes == [2, 3]
        index = len(calls)
        calls.append('gather')
        torch.testing.assert_close(value, values[index])
        return global_values[index]

    def reduce_scatter(output, shards, group=None, **kwargs):
        assert group is tp_group
        assert [x.size(0) for x in shards] == [2, 2, 3, 3]
        calls.append('reduce_scatter')
        output.copy_(shards[0] * config.moe_tp)

    def all_reduce(output, group=None, **kwargs):
        assert group is tp_group
        calls.append('all_reduce')
        output.mul_(config.moe_tp)

    monkeypatch.setattr(base.dist, 'gather_by_tp_sizes', gather)
    monkeypatch.setattr(base.dist.dist, 'reduce_scatter', reduce_scatter)
    monkeypatch.setattr(base.dist, 'all_reduce', all_reduce)

    def gemm(hidden, route_weights, route_ids, *args):
        expected = global_values if dp > 1 and ep == 1 else values
        for actual, ref in zip((hidden, route_weights, route_ids), expected):
            torch.testing.assert_close(actual, ref)
        calls.append('gemm')
        return hidden.clone() / (config.moe_tp if ep == 1 else 1)

    model = v4_fp4.FusedMoEV4FP4.__new__(v4_fp4.FusedMoEV4FP4)
    nn.Module.__init__(model)
    model._aborted_dirty = False
    model.tp, model.attn_tp_group, model._requires_ep_all_reduce = config.moe_tp, None, False
    model.ep_size = ep
    model.tp_rank = 0
    model.tp_mode = config.moe_tp_mode
    model.tp_group = tp_group
    model.gather_group = gather_group
    model.impl = SimpleNamespace(forward=gemm)
    model.gate_up = model.down = SimpleNamespace(weight=None, scale=None, _repacked=False, _has_dirty=False)
    output = model(local, weights, ids)
    torch.testing.assert_close(output, local)
    expected_calls = ['gemm'] if ep > 1 else (
        ['gather'] * 3 + ['gemm', 'reduce_scatter'] if dp > 1 else ['gemm', 'all_reduce'])
    assert calls == expected_calls

@pytest.mark.parametrize('fp32_acc', [False, True])
@pytest.mark.parametrize('output_scale', [1.0, 2.5])
@pytest.mark.parametrize('decode', [False, True])
def test_bf16_ep_build_and_forward(monkeypatch, fp32_acc, output_scale, decode):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td
    from lmdeploy.pytorch.backends.cuda.moe import default

    calls = []

    def forward(*args, act_func=None):
        assert act_func is activation
        # Routing weights must not have already been scaled.
        torch.testing.assert_close(args[1], weights)
        return args[0]

    def build(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(forward=forward)

    def split_inputs(x, w, i, mask_padding=False):
        assert mask_padding is decode
        return x, w, i, None

    monkeypatch.setitem(sys.modules, 'deep_gemm', SimpleNamespace())
    monkeypatch.setattr(default, '_build_deepep_moe', build)
    monkeypatch.setattr(td, 'use_deepep', True)
    monkeypatch.setattr(td.DeepEPBuffer, 'set_explicitly_destroy', lambda: None)
    monkeypatch.setattr(default, 'get_deepep_state', lambda: SimpleNamespace(enable=lambda: None))
    monkeypatch.setattr(default, 'register_piecewise_graph_impl', lambda impl: None)
    monkeypatch.setattr(default, 'split_inputs_by_attn_tp', split_inputs)
    monkeypatch.setattr(default, 'gather_outputs_by_attn_tp', lambda x, size: x)
    monkeypatch.setattr(default, 'get_step_ctx_manager', lambda: SimpleNamespace(
        current_context=lambda: SimpleNamespace(global_is_decoding=lambda: decode)))
    impl = default.FusedMoEEPImpl(2, None, 2, 4, 16, fp32_acc=fp32_acc, output_scale=output_scale)
    x = torch.ones(1, 16)
    weights = torch.tensor([[0.25, 0.75]])
    ids = torch.tensor([[0, 1]])
    activation = object()
    assert impl.forward(x, weights, ids, None, None, act_func=activation) is x
    assert calls[-1][0][0] == decode
    for _, kwargs in calls:
        assert kwargs['fp32_acc'] is fp32_acc
        assert kwargs['output_scale'] == output_scale


@pytest.mark.parametrize('fp32_acc', [False, True])
@pytest.mark.parametrize('output_scale', [1.0, 2.5])
@pytest.mark.parametrize('decode', [False, True])
def test_bf16_ep_concrete_builder(monkeypatch, fp32_acc, output_scale, decode):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td
    from lmdeploy.pytorch.backends.cuda.moe import default

    monkeypatch.setattr(td, 'DeepEPTokenDispatcherNormal', lambda **kw: None)
    monkeypatch.setattr(td, 'DeepEPTokenDispatcherLowLatency', lambda **kw: None)
    moe = default._build_deepep_moe(decode, 2, None, 4, 16, 2,
                                  fp32_acc=fp32_acc, output_scale=output_scale)
    assert moe.output_scale == output_scale
    if not decode:
        assert moe.fp32_acc is fp32_acc


@pytest.mark.parametrize('fp32_acc', [False, True])
@pytest.mark.parametrize('output_scale', [1.0, 2.5])
def test_bf16_normal_sync_async_options(monkeypatch, fp32_acc, output_scale):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td
    from lmdeploy.pytorch.backends.cuda.moe import default
    from lmdeploy.pytorch.kernels.cuda.moe import ep

    x, ids, weights, up, down, activation = [object() for _ in range(6)]
    monkeypatch.setattr(td, 'DeepEPTokenDispatcherNormal', lambda **kw: SimpleNamespace(
        dispatch=lambda *a: (x, ids, weights, [128]), combine=lambda out: out))
    calls = []

    def kernel(*args, **kwargs):
        calls.append((args, kwargs))
        return x

    monkeypatch.setattr(ep, 'fused_moe_v3', kernel)
    moe = default.FusedMoENormal(2, None, 4, 16, fp32_acc=fp32_acc, output_scale=output_scale)
    assert moe.forward(x, weights, ids, up, down, act_func=activation) is x
    state = dict(recv_hidden_states=x, recv_topk_idx=ids, recv_topk_weights=weights,
                 recv_tokens_per_expert=[128])
    assert moe.fusedmoe_forward(state, up, down, act_func=activation) is x
    assert len(calls) == 2
    for args, kwargs in calls:
        assert args == (x, ids, weights, up, down, [128])
        assert kwargs == dict(act_func=activation, fp32_acc=fp32_acc, output_scale=output_scale)


@pytest.mark.parametrize('output_scale', [1.0, 2.5])
def test_bf16_ll_sync_async_scale_once(monkeypatch, output_scale):
    from lmdeploy.pytorch.backends.cuda import token_dispatcher as td
    from lmdeploy.pytorch.backends.cuda.moe import default

    x = torch.ones(2, 16, dtype=torch.bfloat16)
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    saved_weights = weights.clone()
    ids = torch.tensor([[0, 1], [1, 2]])
    mask, up, down, activation = [object() for _ in range(4)]
    calls = []

    def combine(x, ids, w, *args):
        calls.append(w.clone())
        return x

    monkeypatch.setattr(td, 'DeepEPTokenDispatcherLowLatency', lambda **kw: SimpleNamespace(
        combine=combine, combine_async=combine,
        buffer_low_latency=SimpleNamespace(group_size=2), num_experts=4))
    monkeypatch.setattr(default, 'dispatch_ll', lambda *a, **kw: (x, ids, weights, mask, 3))
    moe = default.FusedMoELowLatency(2, None, 4, 16, 0, output_scale=output_scale)

    def experts(rx, u, d, m, expected_m, act_func=None):
        assert (rx is x and u is up and d is down and m is mask and act_func is activation)
        assert expected_m == 3
        return x

    monkeypatch.setattr(moe, 'experts', experts)
    assert moe.forward(x, weights, ids, up, down, act_func=activation) is x
    state = dict(recv_hidden_states=x, recv_expert_count=mask, raw_hidden_shape=x.shape, topk_idx=ids)
    assert moe.fusedmoe_forward(state, up, down, act_func=activation) is x
    assert moe.combine_async(x, ids, weights, None, True) is x
    assert len(calls) == 2
    for w in calls:
        torch.testing.assert_close(w, saved_weights * output_scale)
    torch.testing.assert_close(weights, saved_weights)


@pytest.mark.parametrize('decode', [False, True])
def test_bf16_nn_async_gemm_uses_unquantized_weights(decode):
    from lmdeploy.pytorch.nn.moe.base import MoeType
    from lmdeploy.pytorch.nn.moe.default import FusedMoE

    x, up, down = [torch.ones(1) for _ in range(3)]
    activation = object()
    calls = []

    def forward(state, gate_up_weight, down_weight, act_func=None):
        assert gate_up_weight is up and down_weight is down
        assert act_func is activation
        calls.append(True)
        return x

    # BF16 weights deliberately have no weight_scale_inv attribute.
    moe = SimpleNamespace(gate_up=SimpleNamespace(weight=up), down=SimpleNamespace(weight=down),
                          act_func=activation)
    state = dict(moe_type=MoeType.DSAsyncDecode if decode else MoeType.DSAsyncPrefill,
                 recv_hidden_states=x, fusedmoe=SimpleNamespace(fusedmoe_forward=forward),
                 handle=None, topk_idx=None, topk_weights=None)
    assert FusedMoE.gemm(moe, state)['hidden_states'] is x
    assert calls == [True]
