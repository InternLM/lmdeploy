# Copyright (c) OpenMMLab. All rights reserved.
"""Validate interval exports, ordinary saves, and their overlapping completions."""
import pytest

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.kv_connector.base import KVConnectorOutput
from tests.pytorch.engine.test_compact_inputs_maker import _finish_store_maker, _maker


@pytest.mark.parametrize(('budget', 'interval', 'credits', 'extra_steps'), [
    (128, 256, 3, (256, 512)),  # checkpoint at a forward end
    (192, 256, 3, (256, 512)),  # checkpoint inside a forward
    (128, 0, 3, ()),            # default policy
    (128, 256, 1, ()),          # keep the last credit for ordinary publication
])
def test_interval_snapshots_are_state_only_and_do_not_advance_fa_watermark(monkeypatch, budget, interval,
                                                                          credits, extra_steps):
    monkeypatch.setattr(envs, 'store_prefill_checkpoint_interval', interval)
    maker = _maker(width=4, budget=budget, requests=1, prefix=True, block_size=64, checkpoint_budget=2,
                   store_role='kv_producer', store_credits=credits)
    paging, owner = maker.scheduler, maker.compact_state_manager
    paging.cache_config.prefill_save_last_only = paging.seq_meta.prefill_save_last_only = True
    store = paging.kv_connector.connector_scheduler
    seq = paging.add_session(0).add_sequence(list(range(705)))
    saves = []
    try:
        history = 0
        while history < 705:
            packet = maker._make_forward_inputs(True)
            inputs = packet['inputs']
            assert inputs.history_lengths.tolist() == [history]
            history += inputs.seq_length.item()
            metadata = packet['kv_connector_metadata']
            for save in metadata.save_requests if metadata else ():
                saves.append(save)
                if save.state.boundary_tokens < 704:
                    assert not save.block_ids and not save.logical_block_ids and not save.block_hashes
                    assert seq.seq_id not in store._next_save_block
                    assert not seq.prefix_cache.pending_save.is_pending
                else:
                    assert save.start_block == 0 and len(save.block_ids) == 11
            paging.activate_seqs([seq])
            maker.update_running_seqs([seq], inputs)
            ticket = packet['cache_inputs'].ssm_state_access_id
            paging.state_checkpoints.publish_forward(ticket)
            owner.acknowledge(ticket)
            paging.state_checkpoints.complete_forward(ticket)
        assert [save.state.boundary_tokens for save in saves] == [*extra_steps, 704]
        assert store._next_save_block[seq.seq_id] == 11
        ids = {save.save_id for save in saves}
        failed = {saves[0].save_id} if extra_steps else set()
        paging.update_connector_output(KVConnectorOutput(completed_save_ids=ids, failed_save_ids=failed))
        assert store._next_save_block[seq.seq_id] == 11
        assert not store._inflight_saves and owner._store_refs == 0
    finally:
        _finish_store_maker(maker)
