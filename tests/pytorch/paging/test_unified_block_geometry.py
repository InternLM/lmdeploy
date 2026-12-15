# Copyright (c) OpenMMLab. All rights reserved.
"""Unit tests anchoring every number in DESIGN.md v8 §2.3 / §3.3 (PR-A)."""
import logging
from math import gcd

import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SSMStateCapacity, StateCacheSpec
from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc, CacheTensorSpec
from lmdeploy.pytorch.paging.block_pool import (HOLDER_KINDS, BlockPoolProtocol, HolderRef, UnitFamily,
                                                build_off_mode_geometry, build_unified_pool_geometry,
                                                check_pinned_num_gpu_blocks_floor, compute_kv_page_bytes,
                                                compute_unified_block_bytes, compute_unified_num_gpu_blocks,
                                                derive_state_families, unified_pool_budget_bytes,
                                                validate_state_capacity_for_pool)
from lmdeploy.pytorch.paging.block_pool.contracts import (FAMILY_KV_PAGE, FAMILY_STATE_AUX, FAMILY_STATE_UNIT_CONV,
                                                          FAMILY_STATE_UNIT_REC, SPEC_FAMILY_TO_POOL_FAMILY)
from lmdeploy.pytorch.paging.block_pool.geometry import (DEFAULT_MAX_UNIFIED_BLOCK_BYTES, StateFamilySpec,
                                                         TMA_ALIGNMENT_BYTES, validate_unified_pool_geometry)


def family(pool_family: str, spec_family: str, sigma: int) -> StateFamilySpec:
    """Anchor-table family with only the slot size that matters here."""
    return StateFamilySpec(pool_family=pool_family, spec_family=spec_family, sigma=sigma,
                           prefix_checkpoint=spec_family in ('conv', 'rec'), sub_specs=())


def state_families(conv: int, rec: int, tail: int | None = None) -> list[StateFamilySpec]:
    """Families in declaration order (conv, rec, optional merged tail)."""
    result = [family(FAMILY_STATE_UNIT_CONV, 'conv', conv), family(FAMILY_STATE_UNIT_REC, 'rec', rec)]
    if tail is not None:
        result.append(family(FAMILY_STATE_AUX, 'aux', tail))
    return result


def geom_for(page_bytes: int, families: list[StateFamilySpec],
             blocks: int = 8) -> object:
    """Unified geometry with a multiple-of-pages_per_block page count."""
    block_bytes, pages_per_block = compute_unified_block_bytes(
        page_bytes, families,
        max_unified_block_bytes=max(DEFAULT_MAX_UNIFIED_BLOCK_BYTES, 2 * max(
            f.sigma for f in families)))
    geom = build_unified_pool_geometry(page_bytes, families,
                                       pages_per_block * blocks,
                                       max_unified_block_bytes=max(DEFAULT_MAX_UNIFIED_BLOCK_BYTES,
                                                                   2 * max(f.sigma for f in families)))
    return geom


def check_family(geom, name: str, sigma: int, g: int, u: int, stride: int, block_stride: int, fill: float):
    """Anchor one family row of the §2.3/§3.3 table."""
    family_ = geom.families[name]
    assert family_.sigma == sigma
    assert family_.g == gcd(geom.block_bytes, sigma) == g
    assert geom.slots_per_block(name) == u
    assert geom.slot_stride_id(name) == stride
    assert geom.block_stride_id(name) == block_stride
    assert geom.fill_ratio(name) == pytest.approx(fill, abs=1e-4)
    # Block containment (startup assertion re-checked explicitly).
    assert u * sigma <= geom.block_bytes < (u + 1) * sigma
    # Lemma 1: unit id integrality via gcd.
    assert geom.slot_unit_id(name, 1, 0) == geom.block_stride_id(name)
    assert family_.zero_id == 0


class TestDesignTableAnchors:

    def test_qwen3_next_tp1(self):
        geom = geom_for(1572864, state_families(1769472, 37748736))
        assert geom.block_bytes == 37748736 == 36 * (1 << 20)
        assert geom.pages_per_block == 24
        check_family(geom, FAMILY_STATE_UNIT_CONV, 1769472, 589824, 21, 3, 64, 0.984375)
        check_family(geom, FAMILY_STATE_UNIT_REC, 37748736, 37748736, 1, 1, 1, 1.0)
        check_family(geom, FAMILY_KV_PAGE, 1572864, 1572864, 24, 1, 24, 1.0)

    def test_qwen3_next_tp2(self):
        geom = geom_for(786432, state_families(884736, 18874368))
        assert geom.block_bytes == 18874368 == 18 * (1 << 20)
        assert geom.pages_per_block == 24
        check_family(geom, FAMILY_STATE_UNIT_CONV, 884736, 294912, 21, 3, 64, 0.984375)
        check_family(geom, FAMILY_STATE_UNIT_REC, 18874368, 18874368, 1, 1, 1, 1.0)
        check_family(geom, FAMILY_KV_PAGE, 786432, 786432, 24, 1, 24, 1.0)

    def test_qwen3_5_tp1(self):
        geom = geom_for(2097152, state_families(1179648, 25165824))
        assert geom.block_bytes == 25165824 == 24 * (1 << 20)
        assert geom.pages_per_block == 12
        check_family(geom, FAMILY_STATE_UNIT_CONV, 1179648, 393216, 21, 3, 64, 0.984375)
        check_family(geom, FAMILY_STATE_UNIT_REC, 25165824, 25165824, 1, 1, 1, 1.0)
        check_family(geom, FAMILY_KV_PAGE, 2097152, 2097152, 12, 1, 12, 1.0)

    def test_qwen3_5_tp2(self):
        geom = geom_for(1048576, state_families(589824, 12582912))
        assert geom.block_bytes == 12582912 == 12 * (1 << 20)
        assert geom.pages_per_block == 12
        check_family(geom, FAMILY_STATE_UNIT_CONV, 589824, 196608, 21, 3, 64, 0.984375)
        check_family(geom, FAMILY_STATE_UNIT_REC, 12582912, 12582912, 1, 1, 1, 1.0)
        check_family(geom, FAMILY_KV_PAGE, 1048576, 1048576, 12, 1, 12, 1.0)

    def test_glm5_bf16_tp1_requires_override(self):
        families = state_families(5013504, 142606336, tail=28160)
        with pytest.raises(ValueError, match='max_unified_block_bytes'):
            compute_unified_block_bytes(720896, families)
        block_bytes, pages_per_block = compute_unified_block_bytes(720896,
                                                                  families,
                                                                  max_unified_block_bytes=144 * (1 << 20))
        assert block_bytes == 142737408
        assert pages_per_block == 198
        geom = build_unified_pool_geometry(720896, families, 198 * 8, max_unified_block_bytes=144 * (1 << 20))
        assert geom.block_bytes == 142737408
        check_family(geom, FAMILY_STATE_UNIT_CONV, 5013504, 294912, 28, 17, 484, 0.98353)
        check_family(geom, FAMILY_STATE_UNIT_REC, 142606336, 131072, 1, 1088, 1089, 0.99908)
        check_family(geom, FAMILY_STATE_AUX, 28160, 5632, 5068, 5, 25344, 0.99983)
        check_family(geom, FAMILY_KV_PAGE, 720896, 720896, 198, 1, 198, 1.0)

    def test_glm5_fp8_tp1_requires_override(self):
        families = state_families(5013504, 142606336, tail=28160)
        geom = geom_for(461824, families)
        assert geom.block_bytes == 142703616
        assert geom.pages_per_block == 309
        check_family(geom, FAMILY_STATE_UNIT_CONV, 5013504, 3072, 28, 1632, 46453, 0.98369)
        check_family(geom, FAMILY_STATE_UNIT_REC, 142606336, 1024, 1, 139264, 139359, 0.99932)
        check_family(geom, FAMILY_STATE_AUX, 28160, 5632, 5067, 5, 25338, 0.99988)
        check_family(geom, FAMILY_KV_PAGE, 461824, 461824, 309, 1, 309, 1.0)

    def test_glm5_bf16_tp8_within_default_cap(self):
        geom = geom_for(720896, state_families(626688, 17825792, tail=28160))
        assert geom.block_bytes == 18022400 == 25 * 720896
        assert geom.pages_per_block == 25
        assert geom.block_bytes <= DEFAULT_MAX_UNIFIED_BLOCK_BYTES
        check_family(geom, FAMILY_STATE_UNIT_CONV, 626688, 4096, 28, 153, 4400, 0.97363)
        check_family(geom, FAMILY_STATE_UNIT_REC, 17825792, 65536, 1, 272, 275, 0.98910)
        check_family(geom, FAMILY_STATE_AUX, 28160, 28160, 640, 1, 640, 1.0)
        check_family(geom, FAMILY_KV_PAGE, 720896, 720896, 25, 1, 25, 1.0)

    def test_default_cap_is_64mib(self):
        assert DEFAULT_MAX_UNIFIED_BLOCK_BYTES == 64 * (1 << 20)


class TestConvWidthIndexedConvention:

    def _conv_spec(self, width: int) -> StateCacheSpec:
        return StateCacheSpec('conv', (36, 8192, width), torch.bfloat16, family='conv')

    def test_kernel_minus_one_accepted(self):
        families = derive_state_families([self._conv_spec(3)], conv_kernel_size=4)
        assert families[0].spec_family == 'conv'
        assert families[0].sigma == 36 * 8192 * 3 * 2

    def test_full_kernel_width_rejected(self):
        with pytest.raises(ValueError, match='kernel-1'):
            derive_state_families([self._conv_spec(4)], conv_kernel_size=4)


class TestSchemeAZeroBlock:

    def test_kv_base_offset_and_page_zero(self):
        geom = geom_for(2097152, state_families(1179648, 25165824))
        assert geom.kv_base_offset_bytes == geom.block_bytes
        assert geom.kv_page_byte_addr(0) == geom.block_bytes
        assert geom.kv_page_byte_addr(1) == geom.block_bytes + geom.page_bytes
        assert geom.kv_page_byte_addr(12) == geom.block_bytes + 12 * geom.page_bytes

    def test_zero_slot_and_positive_ids(self):
        geom = geom_for(720896, state_families(626688, 17825792, tail=28160))
        for name in geom.families:
            assert geom.slot_byte_addr(name, 0, 0) == 0
            assert geom.slot_unit_id(name, 0, 0) == 0
            assert geom.unit_id_to_block_slot(name, 0) == (0, 0)
            assert geom.slot_unit_id(name, 1, 0) > 0
            assert geom.slot_byte_addr(name, 1, 0) == geom.block_bytes
        with pytest.raises(ValueError):
            geom.slot_unit_id(FAMILY_STATE_UNIT_REC, 0, 1)
        with pytest.raises(ValueError):
            geom.slot_byte_addr(FAMILY_STATE_UNIT_REC, -1, 0)

    def test_kv_page_block_subpage_mapping(self):
        geom = geom_for(720896, state_families(626688, 17825792, tail=28160))
        ppb = geom.pages_per_block
        assert geom.kv_page_to_block_subpage(0) == (1, 0)
        assert geom.kv_page_to_block_subpage(ppb - 1) == (1, ppb - 1)
        assert geom.kv_page_to_block_subpage(ppb) == (2, 0)
        assert geom.block_to_kv_pages(1) == range(0, ppb)
        assert geom.block_to_kv_pages(3) == range(2 * ppb, 3 * ppb)
        with pytest.raises(ValueError):
            geom.block_to_kv_pages(0)

    def test_unit_id_inverse_roundtrip_multiblock(self):
        """Lemma 2: injectivity and exact inverse over multi-block ranges."""
        geom = geom_for(720896, state_families(626688, 17825792, tail=28160))
        for name in (FAMILY_STATE_UNIT_CONV, FAMILY_STATE_AUX):
            stride = geom.slot_stride_id(name)
            ids = []
            for block in range(1, 6):
                for k in range(geom.slots_per_block(name)):
                    unit_id = geom.slot_unit_id(name, block, k)
                    ids.append(unit_id)
                    assert geom.slot_byte_addr(name, block, k) % geom.families[name].g == 0
                    assert geom.slot_byte_addr(name, block, k) == block * geom.block_bytes + k * geom.families[name].sigma
                    assert geom.unit_id_to_block_slot(name, unit_id) == (block, k)
            assert len(ids) == len(set(ids))
            assert ids == sorted(ids)
            # Non-slot ids in the view range are rejected.
            if stride > 1:
                with pytest.raises(ValueError):
                    geom.unit_id_to_block_slot(name, geom.block_stride_id(name) + 1)


class TestOffModeDegeneration:

    def test_off_mode_geometry(self):
        geom = build_off_mode_geometry(1572864, 100)
        assert not geom.unified
        assert geom.block_bytes == 1572864
        assert geom.pages_per_block == 1
        assert geom.kv_base_offset_bytes == 0
        assert geom.num_unified_blocks == 100 == geom.num_gpu_blocks
        assert set(geom.families) == {FAMILY_KV_PAGE}
        assert geom.state_family_specs == ()
        assert geom.kv_page_byte_addr(0) == 0
        assert geom.kv_page_to_block_subpage(37) == (37, 0)
        assert geom.block_to_kv_pages(37) == range(37, 38)
        assert geom.slot_unit_id(FAMILY_KV_PAGE, 0, 0) == 0
        assert geom.slot_unit_id(FAMILY_KV_PAGE, 5, 0) == 5


class TestDeriveStateFamilies:

    def _glm5_specs(self):
        return [
            StateCacheSpec('glm5_kda_conv', (34, 24576, 3), torch.bfloat16, family='conv'),
            StateCacheSpec('glm5_kda_recurrent', (34, 64, 128, 128), torch.float32, family='rec'),
            StateCacheSpec('glm5_kpool_tail_k', (11, 5, 128), torch.bfloat16, store_cacheable=False,
                           prefix_checkpoint=False, family='aux'),
            StateCacheSpec('glm5_kpool_tail_score', (11, 5, 128), torch.bfloat16, store_cacheable=False,
                           prefix_checkpoint=False, family='aux'),
        ]

    def test_glm5_aux_merge_offsets(self):
        families = derive_state_families(self._glm5_specs())
        assert [f.spec_family for f in families] == ['conv', 'rec', 'aux']
        conv, rec, aux = families
        assert conv.sigma == 34 * 24576 * 3 * 2 == 5013504
        assert rec.sigma == 34 * 64 * 128 * 128 * 4 == 142606336
        assert aux.sigma == 28160
        assert [sub.name for sub in aux.sub_specs] == ['glm5_kpool_tail_k', 'glm5_kpool_tail_score']
        assert [sub.offset_bytes for sub in aux.sub_specs] == [0, 14080]
        assert [sub.nbytes for sub in aux.sub_specs] == [14080, 14080]
        assert aux.prefix_checkpoint is False

    def test_aux_expected_offsets_anchor(self):
        expected = {'glm5_kpool_tail_k': 0, 'glm5_kpool_tail_score': 14080}
        derive_state_families(self._glm5_specs(), expected_aux_offsets=expected)
        with pytest.raises(ValueError, match='Aux offsets mismatch'):
            derive_state_families(self._glm5_specs(),
                                  expected_aux_offsets={'glm5_kpool_tail_k': 14080,
                                                        'glm5_kpool_tail_score': 0})

    def test_duplicate_non_aux_family_rejected(self):
        specs = [
            StateCacheSpec('conv_a', (4, 8192, 3), torch.bfloat16, family='conv'),
            StateCacheSpec('conv_b', (4, 8192, 3), torch.bfloat16, family='conv'),
        ]
        with pytest.raises(ValueError, match='must not be merged'):
            derive_state_families(specs)

    def test_wrong_prefix_checkpoint_rejected(self):
        with pytest.raises(ValueError, match='prefix_checkpoint'):
            derive_state_families([
                StateCacheSpec('tail', (4, 5, 128), torch.bfloat16, store_cacheable=False,
                               prefix_checkpoint=True, family='aux')
            ])
        with pytest.raises(ValueError, match='prefix_checkpoint'):
            derive_state_families([
                StateCacheSpec('conv', (4, 8192, 3), torch.bfloat16, prefix_checkpoint=False,
                               family='conv')
            ])

    def test_checkpoint_store_flag_mismatch_rejected(self):
        with pytest.raises(ValueError, match='store_cacheable'):
            derive_state_families([
                StateCacheSpec('conv', (4, 8192, 3), torch.bfloat16, store_cacheable=False,
                               family='conv')
            ])

    def test_duplicate_names_and_unknown_family_rejected(self):
        with pytest.raises(ValueError, match='Duplicate'):
            derive_state_families([
                StateCacheSpec('x', (2, 4), torch.bfloat16, family='conv'),
                StateCacheSpec('x', (2, 4), torch.bfloat16, family='rec'),
            ])
        with pytest.raises(ValueError, match='family'):
            derive_state_families([StateCacheSpec('x', (2, 4), torch.bfloat16)])

    def test_unaligned_aux_subspec_rejected(self):
        with pytest.raises(ValueError, match='aligned'):
            derive_state_families([
                StateCacheSpec('tail', (4, 5, 15), torch.bfloat16, store_cacheable=False,
                               prefix_checkpoint=False, family='aux')
            ])

    def test_layer_ids_subset_size(self):
        from lmdeploy.pytorch.engine.cache_engine.schema import build_state_cache_tensor_specs

        spec = StateCacheSpec('conv', (8192, 3), torch.bfloat16, layer_ids=[0, 2, 5, 7], family='conv')
        families = derive_state_families([spec])
        expected_bytes = build_state_cache_tensor_specs((), [spec])[0].desc.size
        assert families[0].sigma == expected_bytes == 4 * 8192 * 3 * 2
        assert families[0].sub_specs[0].layer_ids == (0, 2, 5, 7)

class TestComputeKvPageBytes:

    @staticmethod
    def spec(name, numel, dtype=torch.uint8, per_row_contiguous=False):
        desc = CacheDesc(shape=[numel], dtype=dtype)
        return CacheTensorSpec(name=name, desc=desc, per_row_contiguous=per_row_contiguous)

    def test_excludes_per_row_contiguous(self):
        specs = [
            self.spec('k', 512, torch.bfloat16),
            self.spec('v', 512, torch.bfloat16),
            self.spec('routed_experts', 640, torch.uint16, per_row_contiguous=True),
            self.spec('v4_packed_index', 100, torch.uint8, per_row_contiguous=True),
            self.spec('fp8_compressed', 656, torch.float8_e4m3fn, per_row_contiguous=True),
        ]
        per_layer = 512 * 2 + 512 * 2  # only the plain K/V specs enter the page
        assert compute_kv_page_bytes(specs, 12) == per_layer * 12
        assert compute_kv_page_bytes(specs, 11) == per_layer * 11

    def test_invalid_num_layers(self):
        with pytest.raises(ValueError):
            compute_kv_page_bytes([], 0)


class TestSizingRules:

    def test_pool_budget_absorbs_off_mode_state_pool(self):
        """Unified pool = off KV budget + off state pool; a bare ``free * entry`` is
        what starved small budgets (L3 saturation gate)."""
        free, state = 64 << 30, 12 << 30
        assert unified_pool_budget_bytes(free, state, 0.06) == int((free - state) * 0.06) + state
        assert unified_pool_budget_bytes(free, state, 1.0) == free
        assert unified_pool_budget_bytes(free, 0, 0.5) == int(free * 0.5)
        # free < state_reserve: pool is clamped to free memory (state on demand).
        assert unified_pool_budget_bytes(8 << 30, 12 << 30, 0.8) == 8 << 30
        # free == state_reserve boundary.
        assert unified_pool_budget_bytes(12 << 30, 12 << 30, 0.8) == 12 << 30

    def test_auto_sizing_deducts_zero_block_and_rounds(self):
        page = 720896
        ppb = 25
        block = page * ppb
        # Exactly 4 unified blocks + zero block: fits cleanly.
        assert compute_unified_num_gpu_blocks(
            block * 5, page, ppb, num_state_families=2) == 4 * ppb
        # Rounding down mid-block.
        assert compute_unified_num_gpu_blocks(
            block * 5 + block // 2, page, ppb, num_state_families=2) == 4 * ppb

    def test_auto_sizing_insufficient_memory(self):
        page = 720896
        ppb = 25
        block = page * ppb
        with pytest.raises(RuntimeError, match='Insufficient GPU memory'):
            compute_unified_num_gpu_blocks(block * 2, page, ppb, num_state_families=2)

    def test_explicit_pin_rounds_down_with_info_log(self, caplog):
        page = 720896
        ppb = 25
        with caplog.at_level(logging.INFO, logger='lmdeploy'):
            result = compute_unified_num_gpu_blocks(1 << 40,
                                                    page,
                                                    ppb,
                                                    num_state_families=2,
                                                    explicit_num_gpu_blocks=101)
        assert result == 100
        assert any('101' in record.message and '100' in record.message for record in caplog.records)

    def test_explicit_pin_rounding_to_zero_raises(self):
        with pytest.raises(ValueError) as excinfo:
            compute_unified_num_gpu_blocks(1 << 40,
                                           720896,
                                           25,
                                           num_state_families=2,
                                           explicit_num_gpu_blocks=10)
        message = str(excinfo.value)
        assert '25' in message  # pages per unified block (B/页)
        assert '10' in message  # original value

    def test_explicit_pin_below_minimum_raises(self):
        page = 720896
        ppb = 25
        with pytest.raises(ValueError, match='at least 3'):
            compute_unified_num_gpu_blocks(1 << 40,
                                           page,
                                           ppb,
                                           num_state_families=2,
                                           explicit_num_gpu_blocks=2 * ppb)

    def test_negative_pin_rejected(self):
        with pytest.raises(ValueError):
            compute_unified_num_gpu_blocks(1 << 40, 720896, 25, num_state_families=2,
                                           explicit_num_gpu_blocks=-1)

    def test_minimum_family_count_respected(self):
        page = 720896
        ppb = 25
        block = page * ppb
        # Three state families need 4 allocatable blocks (+ zero block).
        with pytest.raises(RuntimeError):
            compute_unified_num_gpu_blocks(block * 4, page, ppb, num_state_families=3)
        assert compute_unified_num_gpu_blocks(block * 5, page, ppb, num_state_families=3) == 4 * ppb


class TestPinnedFloorGate:

    def test_off_mode_matches_engine_checker(self):
        check_pinned_num_gpu_blocks_floor(16)
        check_pinned_num_gpu_blocks_floor(100)
        with pytest.raises(ValueError, match='greater than'):
            check_pinned_num_gpu_blocks_floor(15)
        check_pinned_num_gpu_blocks_floor(0)
        check_pinned_num_gpu_blocks_floor(-5)

    def test_unified_mode(self):
        check_pinned_num_gpu_blocks_floor(50, pages_per_block=25, unified=True)
        with pytest.raises(ValueError, match='rounds down to 0'):
            check_pinned_num_gpu_blocks_floor(10, pages_per_block=25, unified=True)
        with pytest.raises(ValueError, match='minimum of 16'):
            check_pinned_num_gpu_blocks_floor(15, pages_per_block=1, unified=True)
        with pytest.raises(ValueError, match='pages_per_block'):
            check_pinned_num_gpu_blocks_floor(50, pages_per_block=None, unified=True)


class TestCapacityValidation:

    def test_bank_fits(self):
        geom = geom_for(720896, state_families(626688, 17825792, tail=28160))
        capacity = SSMStateCapacity(request_slots=5, max_update_tokens=2)
        rows = validate_state_capacity_for_pool(capacity, geom)
        assert rows == capacity.num_units

    def test_bank_wider_than_block_rejected(self):
        geom = geom_for(720896, state_families(626688, 17825792, tail=28160))
        capacity = SSMStateCapacity(request_slots=5, max_update_tokens=10000)
        with pytest.raises(ValueError):
            validate_state_capacity_for_pool(capacity, geom)


class TestContracts:

    def test_exports(self):
        assert len(HOLDER_KINDS) == 11
        assert HOLDER_KINDS == frozenset({
            'seq', 'trie', 'checkpoint', 'transfer', 'prefetch', 'reservation',
            'state_unit_conv', 'state_unit_rec', 'state_aux', 'store_upload', 'store_load'
        })
        unit = UnitFamily(name=FAMILY_KV_PAGE, g=1024, sigma=1024, num_units=8)
        assert unit.zero_id == 0
        holder = HolderRef(kind='seq', id=1)
        assert (holder.kind, holder.id) == ('seq', 1)
        methods = ('reserve', 'retain', 'release', 'num_free', 'is_evictable', 'repurposable',
                   'holder_kinds', 'iter_holder_kinds', 'check_invariants')
        for method in methods:
            assert hasattr(BlockPoolProtocol, method)
        assert SPEC_FAMILY_TO_POOL_FAMILY == {
            'conv': FAMILY_STATE_UNIT_CONV,
            'rec': FAMILY_STATE_UNIT_REC,
            'aux': FAMILY_STATE_AUX,
        }
        assert TMA_ALIGNMENT_BYTES == 16


class TestCacheConfigValidation:

    def test_state_cache_spec_family(self):
        assert StateCacheSpec('x', (2, 4), torch.bfloat16).family is None
        assert StateCacheSpec('x', (2, 4), torch.bfloat16, family='aux').family == 'aux'
        with pytest.raises(ValueError, match='family'):
            StateCacheSpec('x', (2, 4), torch.bfloat16, family='kv')

    def test_max_unified_block_bytes(self):
        config = CacheConfig(max_batches=2, block_size=16, num_cpu_blocks=0, num_gpu_blocks=100,
                             max_unified_block_bytes=144 * (1 << 20))
        assert config.max_unified_block_bytes == 144 * (1 << 20)
        assert CacheConfig(max_batches=2, block_size=16, num_cpu_blocks=0,
                           num_gpu_blocks=100).max_unified_block_bytes is None
        for bad in (True, 0, -1, 1.5, '64MiB'):
            with pytest.raises(ValueError, match='max_unified_block_bytes'):
                CacheConfig(max_batches=2, block_size=16, num_cpu_blocks=0, num_gpu_blocks=100,
                            max_unified_block_bytes=bad)


class TestModelBuilderFamilies:

    def test_qwen3_5_builder(self):
        from types import SimpleNamespace as NS

        from lmdeploy.pytorch.configurations.qwen3_5 import Qwen3_5ModelConfigBuilder
        text = NS(attn_output_gate=False,
                  layer_types=['linear_attention', 'linear_attention', 'full_attention', 'full_attention'],
                  linear_key_head_dim=128,
                  linear_value_head_dim=128,
                  linear_num_value_heads=32,
                  linear_num_key_heads=16,
                  linear_conv_kernel_dim=4,
                  num_hidden_layers=4,
                  hidden_size=1024,
                  num_attention_heads=8,
                  num_key_value_heads=4,
                  bos_token_id=1,
                  eos_token_id=[2],
                  head_dim=128,
                  vocab_size=1000)
        hf = NS(model_type='qwen3_5',
                text_config=text,
                quantization_config=None,
                architectures=['Qwen3_5ForCausalLM'])
        cfg = Qwen3_5ModelConfigBuilder.build(hf, tp=2, device_type='cuda')
        assert [(spec.name, spec.family) for spec in cfg.state_cache_specs] == [
            ('state_0', 'conv'), ('state_1', 'rec')
        ]
        assert cfg.state_cache_specs[0].shape == (2, 4096, 3)  # kernel-1 kept
        assert cfg.state_cache_specs[0].prefix_checkpoint and cfg.state_cache_specs[0].store_cacheable
        assert cfg.state_cache_specs[1].shape == (2, 16, 128, 128)

    def test_glm5_next_builder(self, monkeypatch):
        import lmdeploy.pytorch.configurations.deepseek_v2 as deepseek_v2

        monkeypatch.setattr(deepseek_v2, 'flash_mla_available', lambda: True)

        from lmdeploy.pytorch.configurations.glm5_next import Glm5NextModelConfigBuilder

        class TextConfig:
            index_kpool = 4
            index_head_dim = 128
            num_hidden_layers = 8
            hidden_size = 1024
            num_attention_heads = 8
            num_key_value_heads = 2
            head_dim = None
            kv_lora_rank = 512
            q_lora_rank = 128
            bos_token_id = 1
            eos_token_id = [2]
            vocab_size = 1000
            dtype = 'bfloat16'
            linear_num_heads = 8
            linear_head_dim = 128
            linear_conv_kernel_dim = 4
            layer_types = ['linear_attention', 'full_attention', 'linear_attention', 'full_attention'] * 2
            mtp_num_hidden_layers = 1
            qk_rope_head_dim = 64
            v_head_dim = None
            qk_nope_head_dim = None
            rope_theta = 10000
            max_position_embeddings = 4096
            partial_rotary_factor = 1.0
            index_topk = 64

        class HFConfig:
            model_type = 'glm5_next'
            text_config = TextConfig()
            quantization_config = None
            architectures = ['Glm5NextForCausalLM']

        cfg = Glm5NextModelConfigBuilder.build(HFConfig(), tp=1, device_type='cuda')
        names = [(spec.name, spec.family, spec.prefix_checkpoint, spec.store_cacheable)
                 for spec in cfg.state_cache_specs]
        assert names == [
            ('glm5_kda_conv', 'conv', True, True),
            ('glm5_kda_recurrent', 'rec', True, True),
            ('glm5_kpool_tail_k', 'aux', False, False),
            ('glm5_kpool_tail_score', 'aux', False, False),
        ]
        # Existing shapes stay intact.
        assert cfg.state_cache_specs[0].shape == (4, 3072, 3)
        assert cfg.state_cache_specs[1].shape == (4, 8, 128, 128)


class TestGeometryValidation:

    def test_non_multiple_pages_rejected(self):
        families = state_families(1179648, 25165824)
        with pytest.raises(ValueError, match='multiple'):
            build_unified_pool_geometry(2097152, families, 12 * 8 + 1)

    def test_minimum_blocks_rejected(self):
        families = state_families(1179648, 25165824)
        with pytest.raises(ValueError, match='minimum'):
            build_unified_pool_geometry(2097152, families, 12 * 2)  # N_B = 3 < 1 + 2 + 1

    def test_validate_rejects_off_mode(self):
        with pytest.raises(ValueError):
            validate_unified_pool_geometry(build_off_mode_geometry(1572864, 100))

    def test_out_of_bounds_block_and_page_rejected(self):
        geom = geom_for(2097152, state_families(1179648, 25165824), blocks=4)
        # N_B = 5 (blocks 0..4), num_gpu_blocks = 48 (pages 0..47)
        with pytest.raises(ValueError, match='out of allocatable range'):
            geom.slot_unit_id(FAMILY_STATE_UNIT_CONV, 5, 0)
        with pytest.raises(ValueError, match='outside'):
            geom.unit_id_to_block_slot(FAMILY_STATE_UNIT_CONV, 5 * geom.block_stride_id(FAMILY_STATE_UNIT_CONV))
        with pytest.raises(ValueError, match='out of range'):
            geom.kv_page_to_block_subpage(48)
        with pytest.raises(ValueError, match='not a KV block'):
            geom.block_to_kv_pages(5)
