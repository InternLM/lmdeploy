# Copyright (c) OpenMMLab. All rights reserved.
import contextvars
import os
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda import kpool as cuda_kpool
from lmdeploy.pytorch.backends.cuda.attention import sparse_mla
from lmdeploy.pytorch.backends.cuda.warmup_manager import WarmupMeta, get_warmup_manager
from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.engine import compile_utils

_MANAGED_ENV_VARS = (
    'TORCHINDUCTOR_COMPILE_THREADS',
    'TORCH_WARM_POOL',
    'LMDEPLOY_DP_INDUCTOR_SINGLE_THREAD',
    'LMDEPLOY_DP_EAGER_ON_RECOMPILE',
)


@pytest.fixture(autouse=True)
def _isolate_compile_env_and_state():
    saved_env = {key: os.environ.get(key) for key in _MANAGED_ENV_VARS}
    inductor_config = sys.modules.get('torch._inductor.config')
    saved_threads = getattr(inductor_config, 'compile_threads', None) if inductor_config is not None else None
    saved_default = None
    if inductor_config is not None and isinstance(getattr(inductor_config, '_config', None), dict):
        entry = inductor_config._config.get('compile_threads')
        if entry is not None and hasattr(entry, 'default'):
            saved_default = entry.default
    saved_logged = compile_utils._LOGGED_COMPILE_THREADS
    for key in _MANAGED_ENV_VARS:
        os.environ.pop(key, None)
    compile_utils._LOGGED_COMPILE_THREADS = False
    try:
        yield
    finally:
        compile_utils.reset_compile_stance()
        compile_utils._LOGGED_COMPILE_THREADS = saved_logged
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        inductor_config = sys.modules.get('torch._inductor.config')
        if inductor_config is not None and saved_threads is not None:
            inductor_config.compile_threads = saved_threads
        if inductor_config is not None and saved_default is not None:
            entry = inductor_config._config.get('compile_threads')
            if entry is not None and hasattr(entry, 'default'):
                entry.default = saved_default


def _build_prod_prefill_seqlens(q_lens: tuple[int, ...], kv_lens: tuple[int, ...], device: str = 'cpu'):
    """Mirror CudaSequenceMetadata.from_step_context dtypes and cu_seqlens slice."""
    q_seqlens = torch.tensor(q_lens, device=device, dtype=torch.int64)
    kv_seqlens = torch.tensor(kv_lens, device=device, dtype=torch.int64)
    cu_seqlens_k = torch.nn.functional.pad(
        torch.cumsum(torch.stack([q_seqlens, kv_seqlens], dim=0), dim=1, dtype=torch.int32),
        (1, 0),
    )[1]
    return q_seqlens, cu_seqlens_k


def test_configure_distributed_inductor_compile_threads_narrowing():
    assert compile_utils.configure_distributed_inductor_compile_threads(DistConfig(dp=1, ep=1, tp=4), 'cuda') is False
    assert 'TORCHINDUCTOR_COMPILE_THREADS' not in os.environ

    assert compile_utils.configure_distributed_inductor_compile_threads(DistConfig(dp=8, ep=8), 'ascend') is False
    assert 'TORCHINDUCTOR_COMPILE_THREADS' not in os.environ

    assert compile_utils.configure_distributed_inductor_compile_threads(DistConfig(dp=8, tp=8, ep=1), 'cuda') is True
    assert os.environ['TORCHINDUCTOR_COMPILE_THREADS'] == '1'
    assert os.environ['TORCH_WARM_POOL'] == '0'

    os.environ.pop('TORCHINDUCTOR_COMPILE_THREADS', None)
    assert compile_utils.configure_distributed_inductor_compile_threads(DistConfig(dp=1, tp=1, ep=8), 'cuda') is True
    assert os.environ['TORCHINDUCTOR_COMPILE_THREADS'] == '1'


def test_configure_distributed_inductor_compile_threads_updates_loaded_config(monkeypatch):
    fake_cfg = SimpleNamespace(compile_threads=32)
    monkeypatch.setitem(sys.modules, 'torch._inductor.config', fake_cfg)

    assert compile_utils.configure_distributed_inductor_compile_threads(DistConfig(dp=8, ep=8), 'cuda') is True
    assert os.environ['TORCHINDUCTOR_COMPILE_THREADS'] == '1'
    assert fake_cfg.compile_threads == 1


def test_configure_distributed_inductor_compile_threads_persists_across_contextvars_and_threads():
    import torch._inductor.config as inductor_config

    assert compile_utils.get_distributed_inductor_runtime_envs(DistConfig(dp=1, tp=4), 'cuda') == {}
    assert compile_utils.get_distributed_inductor_runtime_envs(DistConfig(dp=8, ep=8), 'cuda') == {
        'TORCHINDUCTOR_COMPILE_THREADS': '1',
        'TORCH_WARM_POOL': '0',
    }

    # Simulate torch._inductor.config already initialized with default=32
    # (and unset user_override) before worker init, as happens on Ray workers.
    config_map = getattr(inductor_config, '_config', None)
    if isinstance(config_map, dict) and 'compile_threads' in config_map:
        config_map['compile_threads'].default = 32
    else:
        inductor_config.compile_threads = 32

    ctx_init = contextvars.Context()
    ctx_rpc = contextvars.Context()
    assert ctx_rpc.run(getattr, inductor_config, 'compile_threads') == 32
    assert ctx_init.run(compile_utils.configure_distributed_inductor_compile_threads, DistConfig(dp=8, ep=8), 'cuda')
    assert ctx_init.run(getattr, inductor_config, 'compile_threads') == 1
    assert ctx_rpc.run(getattr, inductor_config, 'compile_threads') == 1

    seen = []
    thread = threading.Thread(target=lambda: seen.append(inductor_config.compile_threads))
    thread.start()
    thread.join()
    assert seen == [1]


def test_configure_distributed_inductor_compile_threads_respects_overrides():
    os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '4'
    assert compile_utils.configure_distributed_inductor_compile_threads(DistConfig(dp=8, ep=8), 'cuda') is False
    assert os.environ['TORCHINDUCTOR_COMPILE_THREADS'] == '4'

    os.environ.pop('TORCHINDUCTOR_COMPILE_THREADS', None)
    os.environ['LMDEPLOY_DP_INDUCTOR_SINGLE_THREAD'] = '0'
    assert compile_utils.configure_distributed_inductor_compile_threads(DistConfig(dp=8, ep=8), 'cuda') is False
    assert 'TORCHINDUCTOR_COMPILE_THREADS' not in os.environ


def test_post_warmup_eager_on_recompile_stance():
    if not hasattr(getattr(torch, 'compiler', None), 'set_stance'):
        pytest.skip('torch.compiler.set_stance unavailable')

    assert compile_utils.set_post_warmup_compile_stance(DistConfig(dp=8, ep=8), 'cuda') is False

    os.environ['LMDEPLOY_DP_EAGER_ON_RECOMPILE'] = '1'
    assert compile_utils.set_post_warmup_compile_stance(DistConfig(dp=1, ep=1, tp=4), 'cuda') is False
    assert compile_utils.set_post_warmup_compile_stance(DistConfig(dp=8, ep=8), 'ascend') is False

    compile_calls = []
    compiled_execs = 0

    def counting_backend(gm, example_inputs):
        compile_calls.append([tuple(t.shape) for t in example_inputs if isinstance(t, torch.Tensor)])

        def runner(*args):
            nonlocal compiled_execs
            compiled_execs += 1
            return gm.forward(*args)

        return runner

    @torch.compile(dynamic=True, backend=counting_backend)
    def fn_warmed(x):
        return x + 1

    @torch.compile(dynamic=True, backend=counting_backend)
    def fn_cold(x):
        return x * 2

    with torch.inference_mode():
        fn_warmed(torch.zeros(4))
        assert len(compile_calls) == 1
        assert compiled_execs == 1

        assert compile_utils.set_post_warmup_compile_stance(DistConfig(dp=8, ep=8), 'cuda') is True

        # Cached shape executes compiled graph without compiling.
        out_hit = fn_warmed(torch.zeros(8))
        assert out_hit.sum().item() == 8.0
        assert len(compile_calls) == 1
        assert compiled_execs == 2

        # Unwarmed 0/1 shape and cold function fall back to eager without compiling.
        out_miss = fn_warmed(torch.zeros(1))
        out_cold = fn_cold(torch.ones(4))
        assert out_miss.sum().item() == 1.0
        assert out_cold.sum().item() == 8.0
        assert len(compile_calls) == 1
        assert compiled_execs == 2

        assert compile_utils.reset_compile_stance() is True
        fn_warmed(torch.zeros(1))
        assert len(compile_calls) == 2


def test_kpool_expand_warmup_registers_and_warms_prefill_and_decode_shapes(monkeypatch):
    calls = []

    def fake_expand(selected, lengths, pool_size, topk, seq_lens=None):
        calls.append((
            tuple(selected.shape),
            tuple(selected.stride()),
            lengths.dtype,
            seq_lens.dtype,
            pool_size,
            topk,
        ))
        return selected

    monkeypatch.setattr(cuda_kpool, 'kpool_expand_groups_cuda', fake_expand)
    warmup_mgr = get_warmup_manager()
    key = 'kpool_expand_groups_4_16'
    saved = warmup_mgr._warmup_calls.pop(key, None)
    try:
        cuda_kpool.register_kpool_warmup(4, 16)
        first = warmup_mgr[key]
        cuda_kpool.register_kpool_warmup(4, 16)
        assert warmup_mgr[key] is first

        meta = WarmupMeta(max_num_tokens=64, max_batch_size=8, dtype=torch.bfloat16)
        first(meta, device='cpu')
        assert calls == [
            ((1, 4), (4, 1), torch.int32, torch.int32, 4, 16),
            ((1, 4), (4, 1), torch.int64, torch.int64, 4, 16),
            ((4, 4), (4, 1), torch.int32, torch.int32, 4, 16),
            ((4, 4), (0, 1), torch.int32, torch.int32, 4, 16),
            ((4, 4), (4, 1), torch.int64, torch.int64, 4, 16),
        ]
    finally:
        if saved is None:
            warmup_mgr._warmup_calls.pop(key, None)
        else:
            warmup_mgr._warmup_calls[key] = saved


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for fullgraph KPool Dynamo trace')
def test_kpool_expand_warmup_eliminates_dynamo_recompiles_cuda():
    torch._dynamo.reset()
    device = torch.device('cuda', torch.cuda.current_device())
    pool_size, topk = 4, 16
    group_budget = topk // pool_size
    warmup = cuda_kpool._KPoolExpandWarmup(pool_size=pool_size, topk=topk)
    meta = WarmupMeta(max_num_tokens=64, max_batch_size=8, dtype=torch.bfloat16)
    warmup.warmup(meta, device=device)

    from torch._dynamo.utils import counters
    after_warmup = counters['frames']['unique_graphs']

    groups = torch.arange(group_budget, device=device, dtype=torch.int32)
    with torch.inference_mode():
        for rows in (1, 2, 3, 64, 4096):
            selected = torch.zeros((rows, group_budget), device=device, dtype=torch.int32)
            lengths32 = torch.ones((rows, ), device=device, dtype=torch.int32)
            seq32 = torch.full((rows, ), pool_size, device=device, dtype=torch.int32)
            cuda_kpool.kpool_expand_groups_cuda(selected, lengths32, pool_size, topk, seq_lens=seq32)
            cuda_kpool.kpool_expand_groups_cuda(groups.expand(rows, -1), lengths32, pool_size, topk, seq_lens=seq32)
            cuda_kpool.kpool_expand_groups_cuda(selected, lengths32.to(torch.int64), pool_size, topk,
                                                seq_lens=seq32.to(torch.int64))

    assert counters['frames']['unique_graphs'] == after_warmup


def test_flashmla_prefill_index_mapper_warmup_eliminates_dynamo_recompiles(monkeypatch):
    torch._dynamo.reset()
    compile_count = 0

    def counting_backend(gm, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return gm.forward

    def eager_try_compile(func, *args, **kwargs):
        compiled = torch.compile(func, dynamic=True, backend=counting_backend)
        compiled(*args, **kwargs)
        return compiled

    mapper = sparse_mla.FlashMLAIndexMapper()
    monkeypatch.setattr(sparse_mla, '_try_dynamic_compile', eager_try_compile)
    monkeypatch.setattr(sparse_mla.FlashMLAIndexMapper, 'build', staticmethod(lambda: mapper))

    warmup = sparse_mla._FlashMLAPrefillIndexMapperWarmup(index_width=32, index_alignment=128)
    meta = WarmupMeta(max_num_tokens=64, max_batch_size=8, dtype=torch.bfloat16)
    warmup.warmup(meta, device='cpu')

    assert compile_count == 3

    # Exercise production-exact int64 q_seqlens + sliced int32 cu_seqlens_k
    # across single-token, multi-token, and multi-request prefill chunks.
    with torch.inference_mode():
        for rows, q_lens, kv_lens in (
            (1, (1, ), (1, )),
            (1, (1, ), (128, )),
            (2, (2, ), (10, )),
            (7, (7, ), (64, )),
            (64, (64, ), (1024, )),
            (2, (1, 1), (4, 8)),
            (3, (1, 2), (4, 8)),
            (10, (3, 7), (16, 32)),
            (12, (4, 4, 4), (10, 20, 30)),
            (25, (1, 8, 16), (64, 128, 256)),
        ):
            indices = torch.zeros((rows, 32), dtype=torch.int32)
            q_seqlens, cu_seqlens_k = _build_prod_prefill_seqlens(q_lens, kv_lens)
            out = mapper.map_flat_prefill(indices, q_seqlens, cu_seqlens_k, index_alignment=128)
            assert out.shape == (rows, 1, 128)

        # Callers passing int32 q_seqlens should normalize to int64 without recompiling.
        indices = torch.zeros((1, 32), dtype=torch.int32)
        out = mapper.map_flat_prefill(
            indices,
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0, 4], dtype=torch.int32),
            index_alignment=128,
        )
        assert out.shape == (1, 1, 128)

    assert compile_count == 3
