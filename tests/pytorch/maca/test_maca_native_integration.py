# Copyright (c) OpenMMLab. All rights reserved.
"""CPU contract tests for the native MetaX MACA backend (no GPU required)."""

import ast
import copy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.maca.cache import MacaCacheBackend
from lmdeploy.pytorch.backends.maca.rejection_sampling import MacaRejectionSamplingImpl
from lmdeploy.pytorch.backends.maca.version import ensure_maca_runtime, parse_maca_version
from lmdeploy.pytorch.configurations.qwen3_5 import Qwen3_5ModelConfigBuilder
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager, is_maca

ROOT = Path(__file__).resolve().parents[3]


def _context(device: str):
    return get_device_manager().context(DeviceContext(device))


def test_native_selection_and_cuda_import_are_isolated():
    """Importing the native MACA backend must not import dlinfer or GPU
    compilers."""
    code = """
import importlib.abc, sys, torch
import lmdeploy
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'dlinfer', 'torch_npu', 'triton', 'flash_attn', 'fla', 'mcoplib'}:
            raise AssertionError('unexpected dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin
before = dict(CudaGraphMixin.__dict__)
compile_before = torch.compile
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.maca import graph_runner, model_config, version
assert get_backend('maca').__module__ == 'lmdeploy.pytorch.backends.maca.op_backend'
assert get_backend('cuda').__module__ == 'lmdeploy.pytorch.backends.cuda.op_backend'
assert dict(CudaGraphMixin.__dict__) == before
assert torch.compile is compile_before
"""
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


def test_no_dlinfer_import_in_native_packages():
    """Native MACA backend and kernel packages must have zero dlinfer
    imports."""
    for relative in ('lmdeploy/pytorch/backends/maca', 'lmdeploy/pytorch/kernels/maca'):
        for path in (ROOT / relative).rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(not name.name.startswith('dlinfer') for name in node.names), path
                elif isinstance(node, ast.ImportFrom):
                    assert not (node.module or '').startswith('dlinfer'), path


def test_front_door_initializes_native_runtime(monkeypatch):
    from lmdeploy.pytorch.backends.maca import runtime
    from lmdeploy.utils import try_import_deeplink

    calls = []
    monkeypatch.setattr(runtime, 'initialize', lambda: calls.append('maca_native'))
    try_import_deeplink('maca')
    try_import_deeplink('cuda')
    assert calls == ['maca_native']


def test_is_maca_device_context():
    with _context('maca'):
        assert is_maca()
    with _context('cuda'):
        assert not is_maca()
    with _context('ascend'):
        assert not is_maca()


def test_maca_runtime_version_validation():
    assert parse_maca_version('2.13.0+metax3.10.3.3') == (3, 10, 3, 3)
    assert parse_maca_version('2.13.0+cu129') is None

    parsed, maca_ver = ensure_maca_runtime(
        torch_version='2.13.0+metax3.10.3.3',
        check_graph_api=False,
        require_metax_build=True,
    )
    assert str(parsed).startswith('2.13.0')
    assert maca_ver == (3, 10, 3, 3)

    with pytest.raises(RuntimeError, match='Unsupported torch version'):
        ensure_maca_runtime(torch_version='2.6.0+metax3.10.3.3', check_graph_api=False)

    with pytest.raises(RuntimeError, match='Unsupported MetaX MACA runtime version'):
        ensure_maca_runtime(torch_version='2.10.0+metax2.9.0', check_graph_api=False)

    with pytest.raises(RuntimeError, match='Expected a MetaX MACA PyTorch build'):
        ensure_maca_runtime(torch_version='2.13.0+cu129', check_graph_api=False, require_metax_build=True)


def test_maca_communicator_builder_accepts_group_name(monkeypatch):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.backends import communicator
    from lmdeploy.pytorch.backends.maca.op_backend import MacaOpsBackend
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, _build_communicators

    monkeypatch.setattr(envs, 'enable_flashinfer_allreduce', False)
    monkeypatch.setattr(envs, 'enable_symm_mem_allreduce', False)
    calls = []

    def build(cpu_group, device_group, dist_config, *, group_name):
        calls.append((cpu_group, device_group, dist_config, group_name))
        return communicator.DeviceCommunicator(device_group)

    monkeypatch.setattr(communicator, 'build_communicator', build)
    tp = DistGroup(cpu_group=object(), gpu_group=object())
    dcp = DistGroup(cpu_group=object(), gpu_group=object())
    config = DistConfig(tp=2)
    context = DistContext(
        dist_config=config,
        attn_tp_group=tp,
        mlp_tp_group=tp,
        moe_tp_group=tp,
        dcp_group=dcp,
        communicator_builder=MacaOpsBackend.build_communicator,
    )
    _build_communicators(context)
    assert calls == [
        (tp.cpu_group, tp.gpu_group, config, 'tp'),
        (dcp.cpu_group, dcp.gpu_group, config, 'dcp'),
    ]
    assert tp.communicator.device_group is tp.gpu_group
    assert dcp.communicator.device_group is dcp.gpu_group

    monkeypatch.setattr(envs, 'enable_flashinfer_allreduce', True)
    with pytest.raises(AssertionError, match='CUDA-specific communicators'):
        MacaOpsBackend.build_communicator(tp.cpu_group, tp.gpu_group, config)


def test_maca_cache_uses_contiguous_layout_and_handles_mixed_dtypes():
    from lmdeploy.pytorch.engine.cache_engine.layout import (
        ContiguousBlockCacheLayout,
        ContiguousStateCacheLayout,
    )
    from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc, CacheTensorSpec

    assert get_backend('maca').get_cache_backend() is MacaCacheBackend
    assert isinstance(MacaCacheBackend.build_state_layout(()), ContiguousStateCacheLayout)

    specs = tuple(
        CacheTensorSpec(name, CacheDesc(shape=[width], dtype=dtype))
        for name, width, dtype in (
            ('key', 256, torch.bfloat16),
            ('value', 256, torch.bfloat16),
            ('scale', 1, torch.float32),
        )
    )
    layout = MacaCacheBackend.build_block_layout(specs, num_layers=2)
    assert isinstance(layout, ContiguousBlockCacheLayout)
    allocation = layout.allocate(num_blocks=3, device='cpu')
    assert [tuple(t.shape) for t in allocation.tensor_views] == [(2, 3, 256), (2, 3, 256), (2, 3, 1)]
    assert [t.dtype for t in allocation.tensor_views] == [torch.bfloat16, torch.bfloat16, torch.float32]


@pytest.mark.parametrize('num_spec_tokens', [0, 1, 3])
def test_qwen35_maca_state_layout_and_spec_guard(num_spec_tokens):
    from lmdeploy.pytorch.backends.maca.model_config import configure_qwen3_5_states

    text = SimpleNamespace(
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        vocab_size=256,
        layer_types=['linear_attention', 'full_attention', 'linear_attention'],
        linear_key_head_dim=8,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=1,
    )
    hf = SimpleNamespace(text_config=text, model_type='qwen3_5', architectures=['Qwen3_5ForConditionalGeneration'])
    cfg = Qwen3_5ModelConfigBuilder.build(
        copy.deepcopy(hf), tp=2, device_type='maca', num_spec_tokens=0
    )
    assert cfg.num_layers == 1
    assert cfg.states_shapes == [((96, 4), torch.bfloat16)] * 2 + [((4, 8, 16), torch.float32)] * 2
    assert not cfg.state_cache_is_indexed and not cfg.state_cache_specs

    configure_qwen3_5_states(cfg, text, tp=2, num_spec_tokens=num_spec_tokens, dtype=torch.bfloat16)
    conv = (96, 4 + num_spec_tokens)
    state = (4, 8, 16) if num_spec_tokens == 0 else (1 + num_spec_tokens, 4, 8, 16)
    assert cfg.states_shapes == [(conv, torch.bfloat16)] * 2 + [(state, torch.float32)] * 2

    with pytest.raises(NotImplementedError, match='MACA Qwen3.5 speculative decoding'):
        Qwen3_5ModelConfigBuilder.build(
            copy.deepcopy(hf),
            tp=2,
            device_type='maca',
            spec_method='qwen3_5_mtp',
            num_spec_tokens=1,
        )


def test_native_operator_builds_and_decision_noncausal_contract():
    from lmdeploy.pytorch.backends.activation import SiluAndMulBuildSpec
    from lmdeploy.pytorch.backends.apply_rotary_emb import ApplyRotaryEmbBuildSpec
    from lmdeploy.pytorch.backends.attention import PagedAttentionBuildSpec
    from lmdeploy.pytorch.backends.causal_conv1d import CausalConv1dBuildSpec
    from lmdeploy.pytorch.backends.flash_attention import FlashAttentionBuildSpec
    from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaMetaBuildSpec, GatedDeltaRuleBuildSpec
    from lmdeploy.pytorch.backends.linear import LinearBuildSpec
    from lmdeploy.pytorch.backends.moe import FusedMoEBuildSpec, SoftmaxTopKBuildSpec
    from lmdeploy.pytorch.backends.multinomial_sampling import MultinomialSamplingBuildSpec
    from lmdeploy.pytorch.backends.norm import RMSNormBuildSpec, RMSNormGatedBuildSpec
    from lmdeploy.pytorch.backends.rejection_sampling import RejectionSamplingBuildSpec

    backend = get_backend('maca')
    specs = [
        SiluAndMulBuildSpec(True),
        ApplyRotaryEmbBuildSpec(),
        RMSNormBuildSpec(128),
        RMSNormGatedBuildSpec(128, activation='silu'),
        CausalConv1dBuildSpec(),
        GatedDeltaMetaBuildSpec(),
        GatedDeltaRuleBuildSpec(),
        PagedAttentionBuildSpec(
            num_heads=16,
            head_dim=256,
            scale=None,
            num_kv_heads=4,
            v_head_dim=256,
            alibi=False,
            sliding_window=None,
            logit_softcapping=0.0,
            causal=True,
            use_flash_mla=False,
            mla_index_topk=None,
            learnable_sink=False,
            block_sparse_size=1,
        ),
        FlashAttentionBuildSpec(
            num_heads=16,
            head_dim=72,
            scale=None,
            num_kv_heads=16,
            v_head_dim=72,
            causal=False,
            sliding_window=None,
            logit_softcapping=0.0,
        ),
        FusedMoEBuildSpec(
            top_k=8,
            num_experts=256,
            renormalize=False,
            hidden_dim=2048,
            ep_size=1,
            ep_group=None,
            layer_idx=0,
            output_dtype=torch.bfloat16,
            num_max_dispatch_tokens_per_rank=128,
        ),
        SoftmaxTopKBuildSpec(8),
        LinearBuildSpec(64, 64, False, torch.bfloat16),
        MultinomialSamplingBuildSpec(),
        RejectionSamplingBuildSpec(),
    ]
    for spec in specs:
        impl = backend.build_op(spec)
        assert type(impl).__module__.startswith('lmdeploy.pytorch.backends.maca'), (spec, type(impl))

    # Intern-Decision-1.5 explicitly requires impl.causal is False.
    noncausal_attn = backend.build_op(
        PagedAttentionBuildSpec(
            num_heads=16,
            head_dim=256,
            scale=None,
            num_kv_heads=4,
            v_head_dim=256,
            alibi=False,
            sliding_window=None,
            logit_softcapping=0.0,
            causal=False,
            use_flash_mla=False,
            mla_index_topk=None,
            learnable_sink=False,
            block_sparse_size=1,
        )
    )
    assert noncausal_attn.causal is False


def test_maca_rejection_sampling_cpu_fallback():
    impl = MacaRejectionSamplingImpl()
    draft = torch.tensor([[1, 3], [2, 3]])
    targets = torch.tensor([[1, 2, 4], [2, 3, 4]])
    output, rejected, last = impl.forward_greedy(targets, draft)
    assert output.tolist() == [[1, 2, -1], [2, 3, 4]]
    assert rejected.tolist() == [1, 0] and last.tolist() == [2, 4]

    logits = torch.full((2, 2, 5), -1000.0)
    logits.scatter_(-1, targets[:, :2, None], 1000.0)
    output, rejected, last = impl.forward(
        logits,
        draft,
        targets[:, -1],
        is_greedy=torch.tensor([True, False]),
        random_seeds=torch.tensor([42, 43]),
        random_offsets=torch.tensor([10, 20]),
    )
    assert output.tolist() == [[1, 2, -1], [2, 3, 4]]
    assert rejected.tolist() == [1, 0] and last.tolist() == [2, 4]


def test_maca_ray_cluster_sets_num_gpus_without_global_env_mutation(monkeypatch):
    import os

    import lmdeploy.pytorch.ray as lm_ray
    from lmdeploy.pytorch.backends.maca import MacaOpsBackend
    from lmdeploy.pytorch.engine.executor import ray_executor as ray_exec_mod

    monkeypatch.delenv('RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.delenv('RAY_ADDRESS', raising=False)
    assert MacaOpsBackend.support_ray() is True
    assert 'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES' not in os.environ

    captured = {}

    class _FakePG:
        bundle_specs = [{'GPU': 1.0}, {'GPU': 1.0}]

        def ready(self):
            return 'pg_ready'

    def _fake_init(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(address_info={'address': 'local'})

    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(lm_ray.ray, 'is_initialized', lambda: False)
    monkeypatch.setattr(lm_ray.ray, 'init', _fake_init)
    monkeypatch.setattr(lm_ray.ray, 'cluster_resources', lambda: {'GPU': 2.0})
    monkeypatch.setattr(lm_ray.ray.util, 'get_current_placement_group', lambda: None)
    monkeypatch.setattr(lm_ray.ray.util, 'get_node_ip_address', lambda: '127.0.0.1')
    monkeypatch.setattr(lm_ray.ray.util, 'placement_group', lambda specs, strategy='PACK': _FakePG())
    monkeypatch.setattr(lm_ray, '_wait_until_pg_ready', lambda pg: None)

    pg, owned = lm_ray.init_ray_cluster(world_size=2, ray_address=None, dp=1, device_type='maca')
    assert owned is True and pg is not None
    assert captured.get('num_gpus') == 2
    assert 'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES' not in os.environ

    # Verify RayExecutor binds MACA workers via Ray's assigned GPU IDs (not enumerate idx).
    assigned = []

    class _FakeWorker:
        def __init__(self, dev):
            self._dev = dev
            self.set_assigned_cuda_device = SimpleNamespace(
                remote=lambda: {'node_ip': '10.0.0.1', 'current_device': dev}
            )

    executor = ray_exec_mod.RayExecutor.__new__(ray_exec_mod.RayExecutor)
    executor.workers = [_FakeWorker(4), _FakeWorker(5)]
    executor._sort_workers = lambda ip, ws: ws
    monkeypatch.setattr(ray_exec_mod, '_get_master_addr', lambda: '10.0.0.1')
    monkeypatch.setattr(ray_exec_mod.ray, 'get', lambda vals: assigned.extend(vals) or vals)

    executor._init_distributed_environment_by_device('maca')
    assert [b['current_device'] for b in assigned] == [4, 5]


def test_qwen3_next_maca_raises_explicit_not_implemented():
    from lmdeploy.pytorch.configurations.qwen3_next import Qwen3NextModelConfigBuilder

    hf = SimpleNamespace(model_type='qwen3_next', layer_types=['linear_attention', 'full_attention'])
    with pytest.raises(NotImplementedError, match='Qwen3-Next packed multi-layer GDN state layout'):
        Qwen3NextModelConfigBuilder.build(hf, tp=1, device_type='maca')


def test_maca_engine_checker_uses_spawn_subprocess(monkeypatch):
    import concurrent.futures
    import multiprocessing as mp

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.engine.engine_checker import EngineChecker

    submitted = []

    class _FakeFuture:
        def __init__(self, fn):
            self._fn = fn

        def result(self):
            return self._fn()

    class _FakePool:
        def __init__(self, mp_context=None):
            self.mp_context = mp_context

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn):
            submitted.append((self.mp_context, fn))
            return _FakeFuture(fn)

    checker = EngineChecker.__new__(EngineChecker)
    checker.engine_config = SimpleNamespace(device_type='maca')
    called = []
    checker._handle_impl = lambda: called.append(True)

    monkeypatch.setattr(envs, 'enable_check_env', True)
    monkeypatch.setattr(mp, 'current_process', lambda: SimpleNamespace(daemon=False))
    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _FakePool)

    checker.handle()
    assert len(submitted) == 1
    assert called == [True]


def test_paged_and_flash_attention_reject_unsupported_specs():
    from lmdeploy.pytorch.backends.attention import PagedAttentionBuildSpec
    from lmdeploy.pytorch.backends.flash_attention import FlashAttentionBuildSpec

    backend = get_backend('maca')
    base_paged = dict(
        num_heads=16,
        head_dim=128,
        scale=None,
        num_kv_heads=4,
        v_head_dim=128,
        alibi=False,
        sliding_window=None,
        logit_softcapping=0.0,
        causal=True,
        use_flash_mla=False,
        mla_index_topk=None,
        learnable_sink=False,
        block_sparse_size=1,
    )

    with pytest.raises(NotImplementedError, match='block_sparse_size=4'):
        backend.build_op(PagedAttentionBuildSpec(**{**base_paged, 'block_sparse_size': 4}))

    with pytest.raises(NotImplementedError, match='FlashMLA'):
        backend.build_op(PagedAttentionBuildSpec(**{**base_paged, 'use_flash_mla': True}))

    with pytest.raises(NotImplementedError, match='FlashMLA'):
        backend.build_op(PagedAttentionBuildSpec(**{**base_paged, 'mla_index_topk': 64}))

    with pytest.raises(NotImplementedError, match='learnable attention sinks'):
        backend.build_op(PagedAttentionBuildSpec(**{**base_paged, 'learnable_sink': True}))

    with pytest.raises(NotImplementedError, match='head_size=576'):
        backend.build_op(PagedAttentionBuildSpec(**{**base_paged, 'head_dim': 576, 'v_head_dim': 512}))

    with pytest.raises(NotImplementedError, match='v_head_size <= head_size'):
        backend.build_op(PagedAttentionBuildSpec(**{**base_paged, 'head_dim': 128, 'v_head_dim': 192}))

    with pytest.raises(NotImplementedError, match='head_dim=576'):
        backend.build_op(
            FlashAttentionBuildSpec(
                num_heads=16,
                head_dim=576,
                scale=None,
                num_kv_heads=1,
                v_head_dim=512,
                causal=True,
                sliding_window=None,
                logit_softcapping=0.0,
            )
        )


def test_attention_prefix_view_helper():
    from lmdeploy.pytorch.kernels.maca.attention import _is_prefix_view

    k_cache = torch.zeros((8, 16, 1, 192), dtype=torch.bfloat16)
    v_prefix = k_cache[..., :128]
    v_offset = k_cache[..., 64:192]
    v_separate = torch.zeros((8, 16, 1, 128), dtype=torch.bfloat16)

    assert _is_prefix_view(v_prefix, k_cache) is True
    assert _is_prefix_view(v_offset, k_cache) is False
    assert _is_prefix_view(v_separate, k_cache) is False
    assert _is_prefix_view(k_cache, k_cache) is False


def test_moe_align_block_size_pytorch_device_only():
    pytest.importorskip('triton')
    from lmdeploy.pytorch.kernels.maca.fused_moe import _moe_align_block_size_pytorch

    topk_ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32)
    s_ids, e_ids, n_pad = _moe_align_block_size_pytorch(topk_ids, block_size=16, num_experts=8)
    assert int(n_pad.item()) == 128
    assert e_ids[:8].tolist() == list(range(8))

    # Skewed multi-block + empty experts + EP sentinel (-1 and >= num_experts).
    skewed = torch.tensor([[7, 7], [0, 7], [7, 7], [-1, 8]], dtype=torch.int32)
    s2, e2, n2 = _moe_align_block_size_pytorch(skewed, block_size=4, num_experts=8)
    assert int(n2.item()) == 12
    assert e2[:4].tolist() == [0, 7, 7, -1]
    assert set(s2[:4].tolist()) == {2, 8}
    assert set(s2[4:12].tolist()) == {0, 1, 3, 4, 5, 8}

    # All-invalid routing (e.g. EP rank receives no local tokens).
    all_invalid = torch.full((4, 2), -1, dtype=torch.int32)
    s3, e3, n3 = _moe_align_block_size_pytorch(all_invalid, block_size=4, num_experts=4)
    assert int(n3.item()) == 0
    assert (e3 == -1).all()
    assert (s3 == 8).all()

    if torch.cuda.is_available():
        inp = topk_ids.cuda()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            _ = _moe_align_block_size_pytorch(inp, block_size=4, num_experts=8)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            cap_s, cap_e, cap_n = _moe_align_block_size_pytorch(inp, block_size=4, num_experts=8)

        inp.copy_(skewed.cuda())
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_s.cpu(), s2)
        assert torch.equal(cap_e.cpu(), e2)
        assert torch.equal(cap_n.cpu(), n2)


def test_runtime_init_and_hardware_gate_require_metax(monkeypatch):
    import importlib.util

    from lmdeploy.pytorch.backends.maca import runtime

    runtime.initialize.cache_clear()
    try:
        monkeypatch.setattr(torch, '__version__', '2.14.1+cu130')
        monkeypatch.setattr(torch.version, 'maca', None, raising=False)
        with pytest.raises(RuntimeError, match='Expected a MetaX MACA PyTorch build'):
            runtime.initialize()
    finally:
        runtime.initialize.cache_clear()

    conftest_path = ROOT / 'tests/pytorch/maca/hardware/conftest.py'
    spec = importlib.util.spec_from_file_location('_maca_hw_conftest_test', conftest_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setenv('LMDEPLOY_RUN_MACA_HARDWARE_TESTS', '1')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

    # NVIDIA CUDA build + NVIDIA GPU must remain disabled even with opt-in env var.
    monkeypatch.setattr(torch, '__version__', '2.14.1+cu130')
    monkeypatch.setattr(torch.version, 'maca', None, raising=False)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda dev=0: 'NVIDIA H200')
    assert mod._is_maca_hardware_enabled() is False

    # MetaX MACA build + MetaX GPU enables hardware tests.
    monkeypatch.setattr(torch, '__version__', '2.13.0+metax3.10.3.3')
    monkeypatch.setattr(torch.version, 'maca', '3.10.3.3', raising=False)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda dev=0: 'MetaX C550-PL')
    assert mod._is_maca_hardware_enabled() is True
