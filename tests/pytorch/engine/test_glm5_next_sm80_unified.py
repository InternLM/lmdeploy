# Copyright (c) OpenMMLab. All rights reserved.
"""PR-C3 SM80 gates: glm5_next config dual gate, routing, aux reroute, and
the CUDA-graph aux binding (DESIGN §2.2, §3.8, §4 PR-C3)."""
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import SSMStateCapacity, StateCacheSpec
from lmdeploy.pytorch.consts import FAMILY_KV_PAGE, FAMILY_STATE_AUX, FAMILY_STATE_UNIT_CONV
from lmdeploy.pytorch.paging.block_pool.routing import resolve_unified_pool_eligibility
from lmdeploy.pytorch.paging.compact_state import SSMStateManager
from lmdeploy.pytorch.paging.state_translation import StateTranslationTable

# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _sm(major):
    return patch('torch.cuda.get_device_capability', return_value=(major, 0)),


def _glm5_specs():
    return [
        StateCacheSpec('conv', (1, 512, 3), torch.bfloat16, family='conv'),
        StateCacheSpec('rec', (1, 4, 64, 64), torch.float32, family='rec'),
        StateCacheSpec('tail_k', (1, 5, 128), torch.bfloat16,
                       store_cacheable=False, prefix_checkpoint=False, family='aux'),
        StateCacheSpec('tail_score', (1, 5, 128), torch.bfloat16,
                       store_cacheable=False, prefix_checkpoint=False, family='aux'),
    ]


def _glm5_model_config(**extra):
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type='glm5_next', use_flash_mla=False),
        llm_config=None,
        model_paradigm='ar',
        state_cache_is_indexed=True,
        state_cache_specs=_glm5_specs(),
        states_shapes=[(spec.shape, spec.dtype) for spec in _glm5_specs()],
        enable_replayssm=False,
        sliding_window=-1,
        num_layers=1,
        k_head_dim=512,
        vocab_size=128,
        use_flash_mla=False,
        mla_index_topk=None,
        reserve_dsa_score_workspace=True,
        is_gated_delta=True,
        update_cache_config_func=None,
        prefix_caching_unsupported_reason=None,
    )
    for key, value in extra.items():
        setattr(config, key, value)
    return config


def _cache_config(**extra):
    config = SimpleNamespace(
        window_size=-1,
        num_cpu_blocks=0,
        num_gpu_blocks=1024,
        use_mooncake_store=False,
        kv_transfer_config=None,
        role=None,
        compact_state_capacity=SSMStateCapacity(4, 2, 1, 0),
        enable_replayssm=False,
    )
    from lmdeploy.pytorch.disagg.config import EngineRole
    config.role = EngineRole.Hybrid
    for key, value in extra.items():
        setattr(config, key, value)
    return config


# ---------------------------------------------------------------------------
# (1) Config dual gate.
# ---------------------------------------------------------------------------


def test_check_env_glm5_next_sm80_requires_tilelang(monkeypatch):
    pytest.importorskip('tilelang')
    (cap_patch, ) = _sm(8)
    with cap_patch, patch.object(envs, 'sparse_mla_backend', 'tilelang'):
        from lmdeploy.pytorch.configurations.glm5_next import _check_env_glm5_next
        _check_env_glm5_next('cuda')  # must not raise


def test_check_env_glm5_next_sm80_rejects_flashmla(monkeypatch):
    (cap_patch, ) = _sm(8)
    with cap_patch, patch.object(envs, 'sparse_mla_backend', 'flashmla'):
        from lmdeploy.pytorch.configurations.glm5_next import _check_env_glm5_next
        with pytest.raises(RuntimeError, match='tilelang'):
            _check_env_glm5_next('cuda')


def test_check_env_glm5_next_sm90_requires_flash_mla(monkeypatch):
    (cap_patch, ) = _sm(9)
    saved = sys.modules.get('flash_mla')
    sys.modules['flash_mla'] = None  # `import flash_mla` now raises ImportError
    try:
        with cap_patch, patch.object(envs, 'sparse_mla_backend', 'flashmla'):
            from lmdeploy.pytorch.configurations.glm5_next import _check_env_glm5_next
            with pytest.raises(ImportError, match='flash_mla'):
                _check_env_glm5_next('cuda')
    finally:
        if saved is None:
            sys.modules.pop('flash_mla', None)
        else:
            sys.modules['flash_mla'] = saved


def test_sm80_prefill_dense_buildable(monkeypatch):
    (cap_patch, ) = _sm(8)
    from lmdeploy.pytorch.configurations.glm5_next import assert_sm80_prefill_dense_buildable
    with cap_patch:
        # FlashMLA unavailable below SM90; the Triton MLA chain must import.
        assert_sm80_prefill_dense_buildable(_glm5_model_config(), _cache_config())


# ---------------------------------------------------------------------------
# (2) Routing.
# ---------------------------------------------------------------------------


def test_routing_glm5_next_sm80_tilelang_eligible(monkeypatch):
    (cap_patch, ) = _sm(8)
    with cap_patch, patch.object(envs, 'sparse_mla_backend', 'tilelang'):
        enabled, reason = resolve_unified_pool_eligibility(_glm5_model_config(), _cache_config())
    assert enabled, reason


def test_routing_glm5_next_sm80_requires_tilelang(monkeypatch):
    (cap_patch, ) = _sm(8)
    with cap_patch, patch.object(envs, 'sparse_mla_backend', 'flashmla'):
        enabled, reason = resolve_unified_pool_eligibility(_glm5_model_config(), _cache_config())
    assert not enabled
    assert 'tilelang' in reason


# ---------------------------------------------------------------------------
# (3) Aux reroute: physical ids follow the translation table.
# ---------------------------------------------------------------------------


def _make_pool(num_blocks=5, page_bytes=16, pages_per_block=4):
    from lmdeploy.pytorch.paging.block_pool.geometry import UnitFamily, UnifiedPoolGeometry
    from lmdeploy.pytorch.paging.block_pool.pool import BlockPool
    block_bytes = num_blocks * 1  # sizes only matter relatively
    families = {
        FAMILY_KV_PAGE: UnitFamily(FAMILY_KV_PAGE, g=page_bytes, sigma=page_bytes, num_units=0),
        FAMILY_STATE_UNIT_CONV: UnitFamily(FAMILY_STATE_UNIT_CONV, g=32, sigma=32, num_units=0),
        FAMILY_STATE_AUX: UnitFamily(FAMILY_STATE_AUX, g=16, sigma=16, num_units=0),
    }
    num_gpu_blocks = (num_blocks - 1) * pages_per_block
    pool_bytes = num_blocks * page_bytes * pages_per_block
    families = {
        name: UnitFamily(name, g=family.g, sigma=family.sigma, num_units=pool_bytes // family.g, zero_id=0)
        for name, family in families.items()
    }
    geometry = UnifiedPoolGeometry(unified=True,
                                   page_bytes=page_bytes,
                                   block_bytes=page_bytes * pages_per_block,
                                   pages_per_block=pages_per_block,
                                   num_gpu_blocks=num_gpu_blocks,
                                   num_unified_blocks=num_blocks,
                                   kv_base_offset_bytes=page_bytes * pages_per_block,
                                   pool_bytes=pool_bytes,
                                   families=families)
    return BlockPool(geometry, num_gpu_reserved=1)


def test_aux_reroute_translates_aux_ids():
    """ssm_aux_state_ids follow the aux translation; state_offsets keep slots."""
    pool = _make_pool(10)
    owner = SSMStateManager(SSMStateCapacity(9, 4, 2, 0), (FAMILY_STATE_UNIT_CONV, ),
                            auxiliary_family=True, block_pool=pool)
    bank = owner.allocate_bank(prefill=True)
    assert bank.aux_physical_id is not None

    # The packet's state_offsets carry the request (cursor) slot.
    state_offsets = torch.tensor([bank.auxiliary_id], dtype=torch.int64)
    # The reroute expression used by InputsMaker (unified mode).
    aux_ids = owner.translate_tensor(FAMILY_STATE_AUX, state_offsets)
    assert int(aux_ids[0]) == bank.aux_physical_id
    assert int(state_offsets[0]) == bank.auxiliary_id
    if bank.aux_physical_id != bank.auxiliary_id:
        assert not torch.equal(aux_ids, state_offsets)

    # Identity fallback outside the unified pool.
    plain = StateTranslationTable(8, (FAMILY_STATE_AUX, ))
    identity = plain.translate_tensor(FAMILY_STATE_AUX, state_offsets)
    assert torch.equal(identity, state_offsets)


# ---------------------------------------------------------------------------
# (4) Graph-frame aux binding.
# ---------------------------------------------------------------------------


def test_graph_frame_aux_binding_is_translated_aux_id():
    """The CUDA graph frame binds `kpool_tail_states` ids from a fixed
    aux-physical-id buffer whose per-frame values equal the translation."""
    from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin

    pool = _make_pool(10)
    owner = SSMStateManager(SSMStateCapacity(9, 4, 2, 0), (FAMILY_STATE_UNIT_CONV, ),
                            auxiliary_family=True, block_pool=pool)
    bank = owner.allocate_bank(prefill=True)
    state_offsets = torch.tensor([bank.auxiliary_id], dtype=torch.int64)
    aux_ids = owner.translate_tensor(FAMILY_STATE_AUX, state_offsets).cuda()

    max_batches = 4
    input_buffers = {
        'qkv_lens': torch.zeros(3, max_batches, dtype=torch.int32),
        'q_seqlens': torch.zeros(max_batches, dtype=torch.int32),
        'kv_seqlens': torch.zeros(max_batches, dtype=torch.int32),
        'q_start_loc': torch.zeros(max_batches, dtype=torch.int32),
        'block_offsets': torch.zeros(max_batches, 2, dtype=torch.int32),
        'local_adapter_ids': torch.zeros(max_batches, dtype=torch.int64),
        'state_ids': torch.full((max_batches, ), -1, dtype=torch.int64),
        'aux_state_ids': torch.full((max_batches, ), -1, dtype=torch.int64),
    }
    # update_inputs_cudagraph copies the runtime cursor slot into this buffer.
    input_buffers['state_ids'][0] = bank.auxiliary_id
    graph_meta = SimpleNamespace(is_ssm=True,
                                 use_mrope=False,
                                 needs_replayssm_force_flush=False,
                                 ssm_state_id_buffers=None,
                                 input_buffers=input_buffers)
    mixin = object.__new__(CudaGraphMixin)
    context = SimpleNamespace(local_adapter_ids=None,
                              state_offsets=state_offsets.cuda(),
                              aux_state_ids=aux_ids,
                              replayssm_force_flush=None)

    mixin.update_context_cudagraph(graph_meta, context)

    bound = context.aux_state_ids
    assert bound is input_buffers['aux_state_ids']
    assert bound.data_ptr() == input_buffers['aux_state_ids'].data_ptr()
    # Bound value equals the translated aux physical id, while the cursor
    # buffer keeps the request slot.
    assert int(bound[0]) == bank.aux_physical_id
    assert int(context.state_offsets[0]) == bank.auxiliary_id

    # Replay with a new runtime value updates the same fixed-address buffer.
    bank2 = owner.allocate_bank(prefill=True)
    aux_ids2 = owner.translate_tensor(FAMILY_STATE_AUX,
                                      torch.tensor([bank2.auxiliary_id], dtype=torch.int64)).cuda()
    context2 = SimpleNamespace(local_adapter_ids=None,
                               state_offsets=torch.tensor([bank2.auxiliary_id]).cuda(),
                               aux_state_ids=aux_ids2,
                               replayssm_force_flush=None)
    mixin.update_context_cudagraph(graph_meta, context2)
    assert context2.aux_state_ids is bound
    assert int(context2.aux_state_ids[0]) == bank2.aux_physical_id
