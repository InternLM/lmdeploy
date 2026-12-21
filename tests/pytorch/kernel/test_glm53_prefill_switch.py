# Copyright (c) OpenMMLab. All rights reserved.
"""Regression coverage for GLM53's model-specific dense/sparse prefill
dispatch."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.attention import use_sparse_mla_prefill


class _Route(Exception):
    pass


class _Tensor:

    def size(self, dim):
        return 8 if dim == 0 else 64

    def __getitem__(self, key):
        return self


class _Attention:
    kv_lora_rank = 512
    index_topk = 2048

    def _kpool_indices(self, *args, **kwargs):
        self.return_indices = kwargs['return_indices']
        self.topk_buffer = kwargs['topk_indices_buffer']
        return 'causal_indices' if self.return_indices else None

    def _forward_prefill_mha(self, *args):
        raise _Route('dense')

    def _absorbed_query(self, *args):
        return _Tensor()

    @property
    def decode_attn_fwd(self):
        return self

    def forward(self, *args, **kwargs):
        assert kwargs['nsa_indices'] == 'causal_indices'
        raise _Route('sparse')


@pytest.fixture
def forward():
    # Compile the actual production method without importing CUDA-only optional dependencies.
    import lmdeploy
    source = Path(lmdeploy.__file__).parent / 'pytorch/models/glm5_next.py'
    tree = ast.parse(source.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'Glm5NextSparseAttention')
    fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '_forward_attention')
    scope = dict(use_sparse_mla_prefill=use_sparse_mla_prefill)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), scope)
    return scope['_forward_attention']


@pytest.mark.parametrize('disable_dense', [False, True])
@pytest.mark.parametrize('length', [128, 1024, 2048, 2049, 4096])
@pytest.mark.parametrize('has_mtp_buffer', [False, True])
def test_prefill_route_and_required_indices(forward, monkeypatch, disable_dense, length, has_mtp_buffer):
    monkeypatch.setattr(envs, 'mla_disable_dense_prefill', disable_dense)
    owner = _Attention()
    buffer = object() if has_mtp_buffer else None
    expected = 'sparse' if disable_dense or length > 2048 else 'dense'
    with pytest.raises(_Route, match=expected):
        forward(owner, None, None, _Tensor(), _Tensor(), None, past_key_value=[_Tensor(), _Tensor()],
                attn_metadata=SimpleNamespace(is_decoding=False, max_kv_seqlen=length),
                tail_k=None, tail_score=None, state_ids=None, topk_indices_buffer=buffer)
    assert owner.return_indices == (expected == 'sparse')
    assert owner.topk_buffer is buffer


@pytest.fixture
def kpool_config(monkeypatch):
    from lmdeploy.hf_configs.configuration_glm5_next import Glm5NextConfig
    from lmdeploy.pytorch.config import DistConfig, ModelConfig

    monkeypatch.setattr('lmdeploy.pytorch.configurations.deepseek_v2.flash_mla_available', lambda: True)
    hf = Glm5NextConfig(architectures=['Glm5NextForConditionalGeneration'])
    return ModelConfig.from_hf_config(hf, dtype='bfloat16', dist_config=DistConfig(tp=2, dcp=2))


@pytest.mark.parametrize('length,disable_dense,sparse', [(2048, False, False), (2048, True, True), (2049, False, True)])
def test_dcp_prefill_plans_only_the_selected_path(monkeypatch, kpool_config, length, disable_dense, sparse):
    from lmdeploy.pytorch import distributed
    from lmdeploy.pytorch.backends.cp_utils import update_dcp_metadata

    monkeypatch.setattr(distributed, 'get_dcp_world_rank', lambda: (2, 0))
    monkeypatch.setattr(envs, 'mla_disable_dense_prefill', disable_dense)
    cache = SimpleNamespace(block_size=64, max_prefill_token_num=8192, max_batches=2)
    step = SimpleNamespace(model_config=kpool_config, cache_config=cache, input_ids=torch.empty(3))
    meta = SimpleNamespace(is_decoding=False, max_kv_seqlen=length, kv_flatten_size=length + 7, dcp_full_kv_chunks=(),
                           kv_seqlens=torch.tensor([length, 7]), q_seqlens=torch.tensor([2, 1]))
    update_dcp_metadata(meta, step)
    if sparse:
        assert meta.dcp_mha_heads_per_chunk is None
        assert not meta.dcp_full_kv_chunks
        assert meta.dcp_prefix_chunks[0].kv_seqlens.tolist() == [length - 2, 6]
        assert meta.dcp_prefill_request_ids.tolist() == [0, 0, 1]
    else:
        assert meta.dcp_mha_heads_per_chunk == 32
        assert meta.dcp_full_kv_chunks[0].kv_seqlens.tolist() == [length, 7]
        assert not meta.dcp_prefix_chunks
        assert meta.dcp_prefill_request_ids is None


def test_dcp_dense_prefill_workspace(monkeypatch, kpool_config):
    from lmdeploy.pytorch.backends.cp_utils import _dcp_mha_heads_per_chunk
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    monkeypatch.setattr(envs, 'mla_disable_dense_prefill', False)
    cache = CacheConfig(max_batches=256, block_size=64, dcp=2, num_cpu_blocks=0, num_gpu_blocks=0)
    executor = ExecutorBase('', kpool_config, cache, None, kpool_config.dist_config, None)
    # At 256 prefix hits the complete projection would exceed 8 GiB on each TP2 rank.
    assert _dcp_mha_heads_per_chunk(kpool_config, cache, 256, 256 * 1025) == 4
    budget = executor._get_dcp_workspace_size(8192)
    assert 256 * 1025 * (512 + 4 * 512) * 2 < budget < 256 * 1025 * 32 * 512 * 2

    # Reducing the prefill limit must still leave room for latent KV and one complete head.
    cache.max_prefill_token_num = 256
    assert _dcp_mha_heads_per_chunk(kpool_config, cache, 256, 256 * 2048) == 1
    assert executor._get_dcp_workspace_size(256) >= 256 * 2048 * (512 + 512) * 2

    # The same reserved space fits all local heads for a small batch of cache hits.
    assert _dcp_mha_heads_per_chunk(kpool_config, cache, 16, 16 * 1025) == 32


@pytest.mark.parametrize('batch,heads', [(128, 32), (129, 16)])
def test_cold_dcp_prefill_bounds_kv_offsets_without_gather(monkeypatch, kpool_config, batch, heads):
    from lmdeploy.pytorch import distributed
    from lmdeploy.pytorch.backends.cp_utils import update_dcp_metadata

    monkeypatch.setattr(distributed, 'get_dcp_world_rank', lambda: (2, 0))
    monkeypatch.setattr(envs, 'mla_disable_dense_prefill', False)
    size = batch * 1024
    cache = SimpleNamespace(max_prefill_token_num=size, max_batches=batch, block_size=64)
    step = SimpleNamespace(model_config=kpool_config, cache_config=cache, input_ids=torch.empty(size))
    meta = SimpleNamespace(is_decoding=False, max_kv_seqlen=1024, kv_flatten_size=size,
                           kv_seqlens=torch.full((batch,), 1024))
    update_dcp_metadata(meta, step)
    assert not meta.dcp_full_kv_chunks
    assert meta.dcp_mha_heads_per_chunk == heads


@pytest.mark.parametrize('disable_dense', [False, True])
def test_decode_is_unaffected(forward, monkeypatch, disable_dense):
    monkeypatch.setattr(envs, 'mla_disable_dense_prefill', disable_dense)
    owner = _Attention()
    with pytest.raises(_Route, match='sparse'):
        forward(owner, None, None, _Tensor(), _Tensor(), None, past_key_value=[_Tensor(), _Tensor()],
                attn_metadata=SimpleNamespace(is_decoding=True, max_kv_seqlen=128),
                tail_k=None, tail_score=None, state_ids=None)
    assert owner.return_indices
