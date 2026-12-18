# Copyright (c) OpenMMLab. All rights reserved.
"""Host slot -> per-family physical id translation and metadata family axis."""
import numpy as np
import pytest
import torch

from lmdeploy.pytorch.compact_state import DEFAULT_UNIT_FAMILIES, SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.config import SSMStateCapacity
from lmdeploy.pytorch.consts import FAMILY_STATE_AUX
from lmdeploy.pytorch.paging.compact_state import SSMStateManager
from lmdeploy.pytorch.paging.state_translation import StateTranslationTable

F = len(DEFAULT_UNIT_FAMILIES)


def _table(num_slots=8):
    return StateTranslationTable(num_slots, DEFAULT_UNIT_FAMILIES)


def test_identity_by_default_and_physical_lookup():
    table = _table()
    assert table.families == DEFAULT_UNIT_FAMILIES
    for slot in range(8):
        assert table.physical(slot) == {'state_unit_conv': slot, 'state_unit_rec': slot}
    assert table.translate('state_unit_conv', [3, 0, 5]).tolist() == [3, 0, 5]
    assert table.translate('state_unit_rec', np.arange(6)).tolist() == list(range(6))


def test_bind_release_and_shape_preservation():
    table = _table()
    table.bind(3, {'state_unit_conv': 40, 'state_unit_rec': 41})
    assert table.physical(3) == {'state_unit_conv': 40, 'state_unit_rec': 41}
    assert table.translate('state_unit_rec', [2, 3, -1]).tolist() == [2, 41, -1]
    # Sequence form covers every family in declaration order.
    table.bind(3, [50, 51])
    assert table.physical(3) == {'state_unit_conv': 50, 'state_unit_rec': 51}
    table.release(3)
    assert table.physical(3) == {'state_unit_conv': 3, 'state_unit_rec': 3}
    for slot, physical in ((8, {f: 1 for f in DEFAULT_UNIT_FAMILIES}), (-1, None)):
        with pytest.raises(ValueError, match='outside the table range'):
            table.bind(slot, physical or {f: 1 for f in DEFAULT_UNIT_FAMILIES})
        with pytest.raises(ValueError, match='outside the table range'):
            table.release(slot)
    with pytest.raises(ValueError, match='missing families'):
        table.bind(2, {'state_unit_conv': 5})
    with pytest.raises(ValueError, match='cover every declared family'):
        table.bind(2, [5])
    with pytest.raises(ValueError, match='non-negative'):
        table.bind(2, {family: -1 for family in DEFAULT_UNIT_FAMILIES})


def test_translate_tensor_dtype_and_shape():
    table = _table()
    table.bind(4, [70, 71])
    int64 = torch.tensor([[1, 4], [-1, 0]])
    out = table.translate_tensor('state_unit_rec', int64)
    assert out.dtype == torch.int64 and out.shape == (2, 2)
    assert out.tolist() == [[1, 71], [-1, 0]]
    int32 = torch.tensor([4, -1], dtype=torch.int32)
    out32 = table.translate_tensor('state_unit_conv', int32)
    assert out32.dtype == torch.int32 and out32.tolist() == [70, -1]
    with pytest.raises(ValueError, match='CPU integer'):
        table.translate_tensor('state_unit_conv', torch.tensor([1.0]))
    with pytest.raises(ValueError, match='Unknown translation family'):
        table.translate('state_aux', [1])


def test_invariants_reject_duplicate_physical_and_zero_drift():
    table = _table()
    table.check_invariants()
    table.bind(2, [20, 21])
    table.check_invariants()
    # Duplicate physical id within the same family must be rejected.
    table.bind(5, [20, 25])
    with pytest.raises(ValueError, match='bound twice'):
        table.check_invariants()
    table.release(5)
    # Same integer physical id in DIFFERENT families is legal (disjoint gcd view spaces).
    table.bind(5, [25, 20])
    table.check_invariants()
    # Duplicate physical id within rec family must be rejected.
    table.bind(6, [26, 20])
    with pytest.raises(ValueError, match='bound twice'):
        table.check_invariants()
    table.release(6)
    # Negative sentinels other than -1 must be preserved without IndexError.
    assert table.translate('state_unit_conv', [-1, -100, 0, 2]).tolist() == [-1, -100, 0, 20]
    # Binding slot 0 to a non-zero physical id must be rejected.
    with pytest.raises(ValueError, match='zero-state slot'):
        table.bind(0, [1, 0])
    fresh = _table()
    fresh._table['state_unit_conv'][0] = 9
    with pytest.raises(ValueError, match='zero-state slot'):
        fresh.check_invariants()

def test_owner_recycle_releases_translation_rows():
    owner = SSMStateManager(SSMStateCapacity(4, 2, 1))
    assert FAMILY_STATE_AUX not in owner.translation.families
    bank = owner.allocate_bank()
    unit_id = bank.unit_ids[0]
    owner.translation.bind(unit_id, {family: unit_id + 100 for family in DEFAULT_UNIT_FAMILIES})
    assert owner.translate('state_unit_rec', [unit_id]).tolist() == [unit_id + 100]
    owner.release_bank(bank)
    # Recycled logical ids never alias a live physical binding.
    assert owner.translate('state_unit_rec', [unit_id]).tolist() == [unit_id]
    assert owner.translation.physical(unit_id) == {
        family: unit_id for family in DEFAULT_UNIT_FAMILIES
    }
    owner.translation.check_invariants()


def test_state_metadata_family_axis_and_validation():
    banks = torch.arange(1, 1 + 2 * 3 * 4).reshape(2, 3, 4).contiguous()
    inputs = torch.zeros(2, 3, dtype=torch.int64)
    outputs = banks[:, :, :1].contiguous()
    metadata = SSMStateMetadata(DEFAULT_UNIT_FAMILIES, banks, inputs, outputs)
    assert metadata.batch == 3 and metadata.width == 1 and not metadata.runtime_is_auxiliary
    family1 = metadata.family(1)
    assert family1.state_ids.shape == (3, 4)
    with pytest.raises(ValueError, match='Unknown compact family'):
        metadata.family('state_aux')
    with pytest.raises(ValueError, match='Unknown compact family index'):
        metadata.index(2)
    assert metadata.index('state_unit_rec') == 1 == metadata.index(1)
    with pytest.raises(ValueError, match=r'\[F,B,V\]'):
        SSMStateMetadata(DEFAULT_UNIT_FAMILIES, banks[0].contiguous(), inputs[0].contiguous(),
                         outputs[0].contiguous())
    with pytest.raises(ValueError, match='one family'):
        SSMStateMetadata((), banks, inputs, outputs)
    with pytest.raises(ValueError, match='batch dimensions'):
        SSMStateMetadata(DEFAULT_UNIT_FAMILIES, banks, torch.zeros(2, 2, dtype=torch.int64), outputs)
    selected = metadata.index_select(torch.tensor([2, 0]))
    assert selected.state_ids.shape == (2, 2, 4)
    for f in range(2):
        torch.testing.assert_close(selected.family(f).state_ids, banks[f, [2, 0]], rtol=0, atol=0)
        torch.testing.assert_close(selected.family(f).input_state_ids, inputs[f, [2, 0]], rtol=0, atol=0)
    merged = metadata.merge(metadata.index_select(torch.tensor([1])))
    assert merged.batch == 4
    for f in range(2):
        torch.testing.assert_close(merged.family(f).state_ids, torch.cat((banks[f], banks[f, 1:2])), rtol=0, atol=0)
    with pytest.raises(ValueError, match='identical families'):
        metadata.merge(SSMStateMetadata(('a', 'b'), banks, inputs, outputs))
    with pytest.raises(ValueError, match='equal bank and update widths'):
        metadata.merge(
            SSMStateMetadata(DEFAULT_UNIT_FAMILIES, banks[:, :, :2].contiguous(), inputs,
                             banks[:, :, :1].contiguous()))


def test_identical_broadcast_is_independent_per_family():
    banks = torch.arange(1, 1 + 2 * 4).reshape(2, 4).contiguous()
    inputs = torch.zeros(2, dtype=torch.int64)
    outputs = torch.full((2, 1), 5, dtype=torch.int64)
    metadata = SSMStateMetadata.identical(DEFAULT_UNIT_FAMILIES, banks, inputs, outputs)
    assert metadata.families == DEFAULT_UNIT_FAMILIES
    assert metadata.state_ids.shape == (2, 2, 4)
    assert torch.equal(metadata.family(0).state_ids, banks)
    assert torch.equal(metadata.family(1).state_ids, banks)
    # Mutating one family must never leak into the other.
    metadata.family(0).state_ids.add_(1000)
    assert torch.equal(metadata.family(1).state_ids, banks)
    single = SSMStateMetadata.identical(('only',), banks, inputs, outputs)
    expected = single.family(0).state_ids.clone()
    single.family(0).state_ids.add_(1)
    torch.testing.assert_close(single.family(0).state_ids, expected + 1, rtol=0, atol=0)


def test_prefill_metadata_flat_and_nested_checkpoint_ids():
    lengths, histories, offsets = [64, 72, 0], [0, 0, 0], [64, 64, 0]
    flat = SSMPrefillMetadata.from_lengths(lengths, histories, checkpoint_ids=[7, 8, -1],
                                           checkpoint_offsets=offsets)
    assert flat.checkpoint_ids.shape == (F, 3)
    assert flat.family('state_unit_conv').checkpoint_ids.tolist() == [7, 8, -1]
    assert flat.family(1).checkpoint_ids.tolist() == [7, 8, -1]
    nested = SSMPrefillMetadata.from_lengths(lengths, histories,
                                             checkpoint_ids=[[7, 8, -1], [70, 80, -1]],
                                             checkpoint_offsets=offsets)
    assert nested.checkpoint_ids.shape == (F, 3)
    assert nested.family(0).checkpoint_ids.tolist() == [7, 8, -1]
    assert nested.family(1).checkpoint_ids.tolist() == [70, 80, -1]
    # Empty rows never carry checkpoints for any family.
    assert not nested.family(1).checkpoint_ids[2] > 0
    with pytest.raises(ValueError, match='declared families'):
        SSMPrefillMetadata.from_lengths(lengths, histories,
                                        checkpoint_ids=[[7, 8, -1]], checkpoint_offsets=offsets)
    with pytest.raises(ValueError, match='chunk boundary'):
        SSMPrefillMetadata.from_lengths(lengths, histories, checkpoint_ids=[[7, 8, -1], [7, 9, -1]],
                                        checkpoint_offsets=[64, 7, 0])
    assert flat.needs_interior_checkpoint
    assert nested.needs_interior_checkpoint
