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


@pytest.mark.parametrize('length,disable_dense,sparse', [(2048, False, False), (2048, True, True), (2049, False, True)])
def test_dcp_prefill_plans_only_the_selected_path(monkeypatch, length, disable_dense, sparse):
    from lmdeploy.pytorch import distributed
    from lmdeploy.pytorch.backends.cp_utils import update_dcp_metadata

    monkeypatch.setattr(distributed, 'get_dcp_world_rank', lambda: (2, 0))
    monkeypatch.setattr(envs, 'mla_disable_dense_prefill', disable_dense)
    model = SimpleNamespace(use_flash_mla=True, head_dim=512, kpool_topk=2048, dcp_interleave=4, mla_index_topk=None)
    step = SimpleNamespace(model_config=model, cache_config=SimpleNamespace(block_size=64), input_ids=torch.empty(3))
    meta = SimpleNamespace(is_decoding=False, max_kv_seqlen=length, kv_flatten_size=length + 7, dcp_full_kv_chunks=(),
                           kv_seqlens=torch.tensor([length, 7]), q_seqlens=torch.tensor([2, 1]))
    update_dcp_metadata(meta, step)
    if sparse:
        assert not meta.dcp_full_kv_chunks
        assert meta.dcp_prefix_chunks[0].kv_seqlens.tolist() == [length - 2, 6]
        assert meta.dcp_prefill_request_ids.tolist() == [0, 0, 1]
    else:
        assert meta.dcp_full_kv_chunks[0].kv_seqlens.tolist() == [length, 7]
        assert not meta.dcp_prefix_chunks
        assert meta.dcp_prefill_request_ids is None


@pytest.mark.parametrize('disable_dense', [False, True])
def test_decode_is_unaffected(forward, monkeypatch, disable_dense):
    monkeypatch.setattr(envs, 'mla_disable_dense_prefill', disable_dense)
    owner = _Attention()
    with pytest.raises(_Route, match='sparse'):
        forward(owner, None, None, _Tensor(), _Tensor(), None, past_key_value=[_Tensor(), _Tensor()],
                attn_metadata=SimpleNamespace(is_decoding=True, max_kv_seqlen=128),
                tail_k=None, tail_score=None, state_ids=None)
    assert owner.return_indices
