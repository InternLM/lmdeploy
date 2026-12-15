# Copyright (c) OpenMMLab. All rights reserved.
"""ID-only worker current boundary, independent of active batch membership."""
import pytest
import torch

from lmdeploy.pytorch.compact_state import DEFAULT_UNIT_FAMILIES, SSMStateCursor, SSMStateMetadata

F = len(DEFAULT_UNIT_FAMILIES)


def _packet(batch, width, base=10):
    bank = torch.arange(base, base + batch * (width + 1), device='cuda').reshape(batch, width + 1)
    return SSMStateMetadata.identical(DEFAULT_UNIT_FAMILIES, bank,
                                      torch.zeros(batch, device='cuda', dtype=torch.long),
                                      bank[:, :1].contiguous())


def _families(values):
    """Broadcast one per-slot table to every family."""
    return values[None].expand(F, -1).contiguous()


@pytest.mark.parametrize('width', [1, 4, 6])
def test_cursor_retains_current_ids_across_batch_drop_and_recycled_slot_reset(monkeypatch, width):
    cursor = SSMStateCursor(8)
    slots = torch.tensor([1, 4, 6], device='cuda')
    cursor.current_ids[:, slots] = 999  # Stale previous occupants, ignored by cold bind.
    packet = _packet(3, width)
    history = torch.zeros(3, device='cuda', dtype=torch.long)
    current = cursor.bind(packet, slots, history)
    assert current.family(0).input_state_ids.tolist() == [0, 0, 0]
    assert (cursor.current_ids[:, slots] == 999).all()  # Bind is observational.
    lengths = torch.tensor([0, 72, 1], device='cuda')

    def forbidden(*args, **kwargs):
        pytest.fail('Cursor selection must not read acceptance or IDs back to the host.')

    with monkeypatch.context() as patch:
        for name in ('cpu', 'item', 'tolist', 'numpy'):
            patch.setattr(torch.Tensor, name, forbidden)
        advanced = cursor.advance(current, slots, (lengths > 0).long(), width=width)
    expected = torch.cat((torch.zeros(1, device='cuda', dtype=torch.long), current.family(0).output_state_ids[1:, 0]))
    torch.testing.assert_close(cursor.current_ids[:, slots], _families(expected), rtol=0, atol=0)
    # Dropping all batch rows must not erase the stopped requests' current IDs.
    empty = advanced.index_select(torch.empty(0, device='cuda', dtype=torch.long))
    assert empty.family(0).input_state_ids.numel() == 0
    replacement = _packet(3, width, base=100)
    resumed = cursor.bind(replacement, slots, lengths)
    torch.testing.assert_close(resumed.family(0).input_state_ids, expected, rtol=0, atol=0)
    torch.testing.assert_close(resumed.family(0).output_state_ids, replacement.family(0).state_ids[:, :1],
                               rtol=0, atol=0)
    # One slot is reused by a new request with history0, others resume.
    recycled = cursor.bind(replacement, slots, torch.tensor([0, 0, 1], device='cuda'))
    assert recycled.family(0).input_state_ids[1] == 0 and recycled.family(0).input_state_ids[2] == expected[2]
    assert (cursor.current_ids[:, 0] == -1).all()


def test_cursor_explicit_source_override_and_dummy_slots_are_one_forward_only():
    cursor = SSMStateCursor(8)
    packet = _packet(5, 4)
    slots = torch.tensor([1, 2, -1, 0, 8], device='cuda')
    histories = torch.ones(5, device='cuda', dtype=torch.long)
    cursor.current_ids[:, 1:3] = torch.tensor([31, 32], device='cuda')
    source = torch.tensor([500, -1, 500, 500, 500], device='cuda')
    before = cursor.current_ids.clone()
    bound = cursor.bind(packet, slots, histories, _families(source))
    assert bound.family(0).input_state_ids.tolist() == [500, 32, -1, -1, -1]
    torch.testing.assert_close(cursor.current_ids, before, rtol=0, atol=0)
    cursor.advance(bound, slots, torch.ones(5, device='cuda', dtype=torch.long))
    resumed = cursor.bind(packet, slots, histories)
    assert resumed.family(0).input_state_ids[:2].tolist() == bound.family(0).output_state_ids[:2, 0].tolist()
    assert (resumed.family(0).input_state_ids[2:] == -1).all()
    assert (cursor.current_ids[:, 0] == -1).all() and torch.equal(cursor.current_ids[:, 3:], before[:, 3:])


def test_cursor_per_family_tables_advance_independently():
    """Non-identity per-family tables: each family tracks its own physical ids."""
    cursor = SSMStateCursor(8)
    bank = torch.arange(10, 10 + 3 * 5, device='cuda').reshape(3, 5)
    logical = SSMStateMetadata.identical(DEFAULT_UNIT_FAMILIES, bank,
                                         torch.zeros(3, device='cuda', dtype=torch.long), bank[:, :1].contiguous())
    # Family 1 owns disjoint physical ids, offset by +1000, same positions.
    shifted = logical.state_ids.clone()
    shifted[1] += 1000
    packet = SSMStateMetadata(DEFAULT_UNIT_FAMILIES, shifted, logical.input_state_ids.clone(),
                              logical.output_state_ids.clone() + torch.tensor([0, 1000], device='cuda')[:, None, None])
    slots = torch.tensor([1, 4, 6], device='cuda')
    histories = torch.zeros(3, device='cuda', dtype=torch.long)
    current = cursor.bind(packet, slots, histories)
    # Fresh history0 resets to the zero-state slot (id 0) in every family.
    assert current.family(0).input_state_ids.tolist() == [0, 0, 0]
    assert current.family(1).input_state_ids.tolist() == [0, 0, 0]
    cursor.advance(current, slots, torch.ones(3, device='cuda', dtype=torch.long))
    expected0 = current.family(0).output_state_ids[:, 0]
    expected1 = current.family(1).output_state_ids[:, 0]
    torch.testing.assert_close(cursor.current_ids[0, slots], expected0, rtol=0, atol=0)
    torch.testing.assert_close(cursor.current_ids[1, slots], expected1, rtol=0, atol=0)
    assert (expected1 - expected0 == 1000).all()
    # Identical positions: shifting back recovers the family-0 table.
    torch.testing.assert_close(cursor.current_ids[1, slots] - 1000, expected0, rtol=0, atol=0)


def test_invalid_acceptance_poison_current_instead_of_retaining_stale_state():
    cursor = SSMStateCursor(2)
    packet = _packet(1, 4)
    slots = torch.ones(1, device='cuda', dtype=torch.long)
    cursor.current_ids[:, 1] = 123
    cursor.advance(packet, slots, torch.tensor([2], device='cuda'))  # Only one prefill final exists.
    assert (cursor.current_ids[:, 1] == -1).all()
    resumed = cursor.bind(packet, slots, torch.ones_like(slots))
    assert resumed.family(0).input_state_ids[0] == -1 and (resumed.family(0).output_state_ids == -1).all()


@pytest.mark.parametrize('slots', [0, 1])
def test_stateless_cursor_is_never_allocated(slots):
    with pytest.raises(ValueError, match='stateless'):
        SSMStateCursor(slots, device='cpu')


def test_cursor_family_mismatch_fails_loudly():
    cursor = SSMStateCursor(8)
    packet = _packet(2, 4)
    renamed = SSMStateMetadata(('other', 'families'), packet.state_ids.clone(), packet.input_state_ids.clone(),
                               packet.output_state_ids.clone())
    slots = torch.tensor([1, 3], device='cuda')
    with pytest.raises(ValueError, match='families'):
        cursor.bind(renamed, slots, torch.zeros(2, device='cuda', dtype=torch.long))
    with pytest.raises(ValueError, match='families'):
        cursor.advance(renamed, slots, torch.zeros(2, device='cuda', dtype=torch.long))


def test_cursor_selection_graph_replays_live_ids_without_host_readback():
    cursor = SSMStateCursor(4)
    packet = _packet(2, 4)
    slots = torch.tensor([1, 3], device='cuda')
    histories = torch.zeros(2, device='cuda', dtype=torch.long)
    counts = torch.ones(2, device='cuda', dtype=torch.long)
    # Compile all variants before capture.
    cursor.advance(cursor.bind(packet, slots, histories), slots, counts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        bound = cursor.bind(packet, slots, histories)
        next_ids = cursor.advance(bound, slots, counts)
    for history in (0, 72, 73):
        histories.fill_(history)
        before = cursor.current_ids[:, slots].clone()
        graph.replay()
        expected_source = torch.zeros_like(before) if history == 0 else before
        torch.testing.assert_close(bound.family(0).input_state_ids, expected_source[0], rtol=0, atol=0)
        torch.testing.assert_close(cursor.current_ids[:, slots], bound.family(0).output_state_ids[:, 0][None].expand(
            F, -1).contiguous(), rtol=0, atol=0)
        torch.testing.assert_close(next_ids.family(0).input_state_ids, bound.family(0).output_state_ids[:, 0],
                                   rtol=0, atol=0)


@pytest.mark.parametrize('graph', [False, True])
def test_prefill_final_checkpoint_is_single_output_and_next_plan_is_private(graph):
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata

    cursor = SSMStateCursor(5)
    packet = _packet(3, 4)
    slots = torch.tensor([1, 2, 3], device='cuda')
    histories = torch.tensor([2048, 2048, 0], device='cuda')
    source = torch.tensor([500, 500, -1], device='cuda')
    prefill = SSMPrefillMetadata.from_lengths([64, 72, 56], [2048, 2048, 0],
                                               checkpoint_ids=[600, 601, 602],
                                               checkpoint_offsets=[64, 64, 56]).to_device('cuda')

    def bind():
        return cursor.bind(packet, slots, histories, _families(source), prefill=prefill)

    bound = bind()
    if graph:
        torch.cuda.synchronize()
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=torch.cuda.Stream()):
            bound = bind()
        capture.replay()
    assert bound.family(0).input_state_ids.tolist() == [500, 500, 0]
    assert bound.family(0).output_state_ids[:, 0].tolist() == [600, 15, 602]
    before = packet.family(0).state_ids.clone()
    advanced = cursor.advance(bound, slots, torch.ones(3, device='cuda', dtype=torch.int64), width=4)
    assert advanced.family(0).input_state_ids.tolist() == [600, 15, 602]
    assert not torch.isin(advanced.family(0).output_state_ids, torch.tensor([500, 600, 601, 602],
                                                                            device='cuda')).any()
    torch.testing.assert_close(before, packet.family(0).state_ids, rtol=0, atol=0)
    retained = cursor.bind(packet, slots, histories + 64)
    assert retained.family(0).input_state_ids.tolist() == [600, 15, 602]
    assert retained.family(0).output_state_ids[:, 0].tolist() == [10, 16, 20]


@pytest.mark.parametrize('checkpoint', [10, 500])
def test_final_checkpoint_bank_or_source_alias_fails_closed(checkpoint):
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata

    cursor = SSMStateCursor(2)
    packet = _packet(1, 1)
    meta = SSMPrefillMetadata.from_lengths([64], [2048], checkpoint_ids=[checkpoint],
                                            checkpoint_offsets=[64]).to_device('cuda')
    bound = cursor.bind(packet, torch.tensor([1], device='cuda'), torch.tensor([2048], device='cuda'),
                         _families(torch.tensor([500], device='cuda')), prefill=meta)
    assert bound.family(0).input_state_ids.tolist() == [-1]
    assert bound.family(0).output_state_ids.tolist() == [[-1]]
