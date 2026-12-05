import numpy as np
import pytest

from lmdeploy.pytorch.messages import UpdateTokenMode
from lmdeploy.pytorch.paging import Scheduler

from ._utils import BlockTrieTestMixin


class TestStateCheckpointLifecycle(BlockTrieTestMixin):

    def test_scan_preserves_recent_endpoints_and_leaves_room_for_forks(
            self, ssm_scheduler):
        scheduler = ssm_scheduler
        lifecycle = scheduler.state_checkpoints
        nodes = []
        for i in range(4):
            _, node, _ = self._add_published_ssm_checkpoint(scheduler, [i + 1] * scheduler.seq_meta.block_size)
            node.state_checkpoint.last_access_time = i
            node.state_checkpoint.prefer_retention = i < 3
            nodes.append(node)

        # Three endpoints compete for two protected places. The oldest can
        # still make room for a new branch even though it was an endpoint.
        assert lifecycle.evict(1) == 1 and nodes[0].state_checkpoint is None
        # A subsequent scan now recycles its own newer, unproven checkpoint.
        assert lifecycle.evict(1) == 1 and nodes[3].state_checkpoint is None
        assert all(n.state_checkpoint is not None for n in nodes[1:3])

    def test_ssm_checkpoint_save_publishes_to_sparse_index(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        state_idx = block_trie.state_checkpoints.reserve_save(seq)
        node = seq.prefix_cache.trie_cursor

        assert state_idx >= 0
        assert seq.prefix_cache.pending_save.slot == state_idx
        assert not node.state_checkpoint.published
        assert node.state_checkpoint.exact_match_data is None

        assert block_trie.state_checkpoints.publish_save(seq)
        assert node.state_checkpoint.published
        assert seq.prefix_cache.pending_save.slot == -1
        match_data = node.state_checkpoint.exact_match_data
        assert match_data is not None
        assert np.array_equal(match_data.token_ids, token_ids)
        assert not np.shares_memory(match_data.token_ids, seq.history_cache.get_real())
        assert not match_data.token_ids.flags.writeable
        assert not match_data.block_ids.flags.writeable
        expected_blocks = seq.logical_blocks.get_real_blocks()[:len(token_ids) // block_size]
        assert np.array_equal(match_data.block_ids, expected_blocks)
        assert not np.shares_memory(match_data.block_ids, expected_blocks)

        seq = sess.add_sequence(token_ids + [2])
        block_trie.match(seq)

        assert seq.num_history_ids == block_size * 2
        assert seq.prefix_cache.restore.slot == state_idx

    def test_ssm_restore_pin_survives_tail_allocation(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        checkpoint_tokens = [1] * block_size * 2
        suffix_tokens = [2] * block_size * 3 + [3]

        _, checkpoint_node, state_idx = self._add_published_ssm_checkpoint(ssm_scheduler, checkpoint_tokens)

        seq = ssm_scheduler.add_session(100).add_sequence(checkpoint_tokens + suffix_tokens)
        block_trie.match(seq)
        assert seq.num_history_ids == block_size * 2
        assert seq.prefix_cache.restore.slot == state_idx
        assert seq.prefix_cache.restore.node is checkpoint_node

        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        assert seq.prefix_cache.trie_cursor is not checkpoint_node
        assert seq.prefix_cache.restore.node is checkpoint_node

        assert block_trie.state_checkpoints.pin_restore(seq)
        assert checkpoint_node.state_checkpoint.pin_count == 1
        assert block_trie.state_checkpoints.unpin_restore(seq)
        assert checkpoint_node.state_checkpoint.pin_count == 0
        assert seq.prefix_cache.restore.node is None

    def test_release_paging_resources_clears_unpinned_ssm_restore(self, ssm_scheduler):
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        checkpoint_tokens = [1] * block_size * 2

        _, checkpoint_node, state_idx = self._add_published_ssm_checkpoint(ssm_scheduler, checkpoint_tokens)

        seq = ssm_scheduler.add_session(100).add_sequence(checkpoint_tokens + [2])
        block_trie.match(seq)
        assert seq.prefix_cache.restore.slot == state_idx
        assert seq.prefix_cache.restore.node is checkpoint_node
        assert not seq.prefix_cache.restore.pinned

        seq.state.release_paging_resources()

        assert not seq.prefix_cache.restore.is_selected
        assert seq.prefix_cache.restore.node is None
        assert checkpoint_node.state_checkpoint.pin_count == 0

    def test_ssm_checkpoint_release_rejects_pinned_state(self, ssm_scheduler):
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        token_ids = [1] * block_size * 2

        _, checkpoint_node, state_idx = self._add_published_ssm_checkpoint(ssm_scheduler, token_ids)

        seq = ssm_scheduler.add_session(100).add_sequence(token_ids + [2])
        block_trie.match(seq)
        assert seq.prefix_cache.restore.slot == state_idx
        assert block_trie.state_checkpoints.pin_restore(seq)

        with pytest.raises(RuntimeError, match='Cannot release a pinned'):
            block_trie.state_checkpoints.release_checkpoint(checkpoint_node)

        assert block_trie.state_checkpoints.unpin_restore(seq)
        block_trie.state_checkpoints.release_checkpoint(checkpoint_node)

    def test_ssm_checkpoint_restore_unpin_detects_lost_pin(self, ssm_scheduler):
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        token_ids = [1] * block_size * 2

        _, checkpoint_node, state_idx = self._add_published_ssm_checkpoint(ssm_scheduler, token_ids)

        seq = ssm_scheduler.add_session(100).add_sequence(token_ids + [2])
        block_trie.match(seq)
        assert seq.prefix_cache.restore.slot == state_idx
        assert block_trie.state_checkpoints.pin_restore(seq)
        checkpoint_node.state_checkpoint.pin_count = 0

        with pytest.raises(RuntimeError, match='lost its node reference'):
            block_trie.state_checkpoints.unpin_restore(seq)

        checkpoint_node.state_checkpoint.pin_count = 1
        assert block_trie.state_checkpoints.unpin_restore(seq)

    def test_ssm_checkpoint_published_index_is_idempotent(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        node = seq.prefix_cache.trie_cursor
        block_trie.state_checkpoints._reserve_checkpoint(node, node.prefix_len)

        block_trie.state_checkpoints._publish_checkpoint(node, seq)
        match_data = node.state_checkpoint.exact_match_data
        block_trie.state_checkpoints._publish_checkpoint(node, seq)

        key = block_trie._checkpoint_index.make_node_key(node)
        assert node.state_checkpoint.exact_match_data is match_data
        assert block_trie._checkpoint_index._buckets[key] == [node]
        assert block_trie._checkpoint_index._steps_by_adapter[node.adapter_name] == {node.prefix_len}

    def test_ssm_checkpoint_unindex_removes_duplicate_entries(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        node = seq.prefix_cache.trie_cursor
        block_trie.state_checkpoints._reserve_checkpoint(node, node.prefix_len)
        block_trie.state_checkpoints._publish_checkpoint(node, seq)
        key = block_trie._checkpoint_index.make_node_key(node)
        block_trie._checkpoint_index._buckets[key].extend([node, node])

        block_trie.state_checkpoints.release_checkpoint(node)

        assert key not in block_trie._checkpoint_index._buckets
        assert node.adapter_name not in block_trie._checkpoint_index._steps_by_adapter
        assert node.state_checkpoint is None

    def test_ssm_checkpoint_pending_save_discard_releases_slot(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2 + [2]

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        free_blocks = block_mgr.get_num_free_gpu_blocks()
        free_states = ssm_scheduler.state_manager.get_num_free_checkpoint()
        state_idx = block_trie.state_checkpoints.reserve_save(seq)
        node = seq.prefix_cache.trie_cursor

        assert state_idx >= 0
        assert node.state_checkpoint.slot == state_idx
        assert not node.state_checkpoint.published
        assert node.state_checkpoint.frozen_block_id >= 0
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks - 1
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states - 1

        assert block_trie.state_checkpoints.discard_save(seq)
        assert seq.prefix_cache.pending_save.slot == -1
        assert seq.prefix_cache.pending_save.step == 0
        assert seq.prefix_cache.pending_save.node is None
        assert node.state_checkpoint is None
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states

    def test_ssm_checkpoint_publish_allows_sequence_to_advance_past_save_step(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        save_step = block_size * 2
        token_ids = [1] * save_step

        seq = sess.add_sequence(token_ids)
        seq.set_step(save_step - 1)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        state_idx = block_trie.state_checkpoints.reserve_decode_snapshot()
        node = seq.prefix_cache.trie_cursor

        assert state_idx >= 0
        seq.update_token_ids([2], mode=UpdateTokenMode.DECODE)

        assert block_trie.state_checkpoints.publish_decode_snapshot(seq, save_step, state_idx)
        assert seq.prefix_cache.decode_checkpoint_node is node
        assert node.state_checkpoint.published

    def test_ssm_checkpoint_publish_failure_discards_detached_pending_slot(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        free_states = ssm_scheduler.state_manager.get_num_free_checkpoint()
        state_idx = block_trie.state_checkpoints.reserve_save(seq)
        node = seq.prefix_cache.trie_cursor

        assert state_idx >= 0
        node.detach_leaf()

        assert not block_trie.state_checkpoints.publish_save(seq)
        assert seq.prefix_cache.pending_save.slot == -1
        assert seq.prefix_cache.pending_save.step == 0
        assert seq.prefix_cache.pending_save.node is None
        assert node.state_checkpoint is None
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states

    def test_ssm_checkpoint_rejects_mismatched_sequence_cursor(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        free_states = ssm_scheduler.state_manager.get_num_free_checkpoint()
        state_idx = block_trie.state_checkpoints.reserve_save(seq)
        node = seq.prefix_cache.trie_cursor

        assert state_idx >= 0
        seq.history_cache = seq.history_cache.clone()
        assert not np.shares_memory(node.token_ids, seq.history_cache.get_real())
        seq.history_cache[block_size * 2 - 1] = 9

        with pytest.raises(RuntimeError, match='mismatched sequence cursor'):
            block_trie.state_checkpoints.publish_save(seq)

        assert seq.prefix_cache.pending_save.slot == -1
        assert seq.prefix_cache.last_decode_save_step == -1
        assert node.state_checkpoint is None
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states

    def test_ssm_checkpoint_publish_index_error_rolls_back_publication(self, ssm_scheduler, monkeypatch):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        free_states = ssm_scheduler.state_manager.get_num_free_checkpoint()
        state_idx = block_trie.state_checkpoints.reserve_save(seq)
        node = seq.prefix_cache.trie_cursor
        key = (node.adapter_name, node.prefix_len, node.block_hash)
        checkpoint_lifecycle = block_trie.state_checkpoints
        add_to_index = checkpoint_lifecycle._index.add

        def fail_after_index(checkpoint_node):
            add_to_index(checkpoint_node)
            raise RuntimeError('injected index failure')

        monkeypatch.setattr(checkpoint_lifecycle._index, 'add', fail_after_index)
        with pytest.raises(RuntimeError, match='injected index failure'):
            block_trie.state_checkpoints.publish_save(seq)

        assert state_idx >= 0
        assert seq.prefix_cache.pending_save.slot == -1
        assert seq.prefix_cache.pending_save.step == 0
        assert seq.prefix_cache.pending_save.node is None
        assert node.state_checkpoint is None
        assert key not in block_trie._checkpoint_index._buckets
        assert node.adapter_name not in block_trie._checkpoint_index._steps_by_adapter
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states

    @pytest.mark.parametrize('num_slots', [1, 8])
    def test_ssm_decode_checkpoint_replaces_previous_unpinned_state(
            self, ssm_cache_config, scheduler_config, seq_meta, num_slots):
        ssm_cache_config.num_state_caches = num_slots + 1
        ssm_cache_config.prefix_cache_state_budget = num_slots
        ssm_cache_config.prefill_save_alignment = seq_meta.block_size * 4
        scheduler = Scheduler(scheduler_config, ssm_cache_config, seq_meta=seq_meta)
        checkpoints = scheduler.state_checkpoints
        block_size = scheduler.seq_meta.block_size
        seq = scheduler.add_session(0).add_sequence([1] * (2 * block_size))
        for step in (2 * block_size, 3 * block_size):
            scheduler.block_manager.allocate(seq)
            scheduler.block_trie.allocate(seq)
            slot = checkpoints.reserve_decode_snapshot()
            assert slot >= 0
            assert checkpoints.publish_decode_snapshot(seq, step, slot)
            assert seq.prefix_cache.last_decode_save_step == step
            assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 1
            seq.update_token_ids([2] * block_size, mode=UpdateTokenMode.DECODE)

    @pytest.mark.parametrize('blocked_by', ['pinned', 'pending', 'unallocated'])
    def test_decode_publication_keeps_old_checkpoint_when_replacement_is_blocked(self, ssm_scheduler, blocked_by):
        scheduler = ssm_scheduler
        checkpoints = scheduler.state_checkpoints
        block_size = scheduler.seq_meta.block_size
        step = 2 * block_size
        seq = scheduler.add_session(0).add_sequence([1] * step)
        scheduler.block_manager.allocate(seq)
        scheduler.block_trie.allocate(seq)
        old_slot = checkpoints.reserve_decode_snapshot()
        assert checkpoints.publish_decode_snapshot(seq, step, old_slot)
        old_node = seq.prefix_cache.decode_checkpoint_node
        seq.update_token_ids([2] * block_size, mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq)
        if blocked_by != 'unallocated':
            scheduler.block_trie.allocate(seq)
        if blocked_by == 'pinned':
            old_node.state_checkpoint.pin_count = 1
        elif blocked_by == 'pending':
            other = scheduler.add_session(1).add_sequence([1] * step + [2] * block_size)
            scheduler.block_manager.allocate(other)
            scheduler.block_trie.allocate(other)
            assert checkpoints.reserve_save(other) >= 0
        slot = checkpoints.reserve_decode_snapshot()
        assert slot >= 0
        assert not checkpoints.publish_decode_snapshot(seq, step + block_size, slot)
        scheduler.state_manager.free_checkpoint_state(slot)
        assert seq.prefix_cache.decode_checkpoint_node is old_node
        assert old_node.state_checkpoint.slot == old_slot
        assert old_node.state_checkpoint.published
        assert seq.prefix_cache.last_decode_save_step == step

    def test_ssm_checkpoint_save_uses_explicit_chunk_step(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        checkpoint_step = block_size * 2
        token_ids = [1] * block_size * 4 + [2]

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        state_idx = block_trie.state_checkpoints.reserve_save(seq, step=checkpoint_step)

        assert state_idx >= 0
        assert seq.prefix_cache.pending_save.slot == state_idx
        assert seq.prefix_cache.pending_save.step == checkpoint_step

        # Long-context chunking advances the sequence step before the executor
        # output is completed. The checkpoint should still attach to the
        # ancestor node for the chunk boundary.
        seq.set_step(checkpoint_step)
        assert block_trie.state_checkpoints.publish_save(seq)

        seq = sess.add_sequence(token_ids[:checkpoint_step] + [3])
        block_trie.match(seq)

        assert seq.num_history_ids == checkpoint_step
        assert seq.prefix_cache.restore.slot == state_idx

    def test_ssm_checkpoint_save_owns_and_releases_partial_tail(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2 + [2]

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        source_block = seq.logical_blocks[2]
        free_blocks = block_mgr.get_num_free_gpu_blocks()
        free_states = ssm_scheduler.state_manager.get_num_free_checkpoint()

        state_idx = block_trie.state_checkpoints.reserve_save(seq)
        node = seq.prefix_cache.pending_save.node

        assert state_idx >= 0
        checkpoint = node.state_checkpoint
        assert checkpoint.step == block_size * 2 + 1
        assert checkpoint.frozen_block_id >= 0
        assert checkpoint.frozen_block_id != source_block
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks - 1
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states - 1

        assert block_trie.state_checkpoints.publish_save(seq)
        block_trie.state_checkpoints.release_checkpoint(node)

        assert node.state_checkpoint is None
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states

    def test_prepare_restore_batch_owns_partial_checkpoint_copy_pairs(self, ssm_scheduler):
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        checkpoint_tokens = [1] * block_size * 2 + [2]
        checkpoint_seq, checkpoint_node, state_idx = self._add_published_ssm_checkpoint(
            ssm_scheduler,
            checkpoint_tokens,
        )
        checkpoint_seq.session.remove_sequence(checkpoint_seq)
        seq = ssm_scheduler.add_session(100).add_sequence(checkpoint_tokens + [3])

        output = ssm_scheduler.schedule(is_prefill=True)
        copy_plan = block_trie.state_checkpoints.prepare_restore_batch([seq])

        checkpoint = checkpoint_node.state_checkpoint
        assert output.running == [seq]
        assert seq.prefix_cache.restore.pinned
        assert copy_plan.state_pairs == ((state_idx, seq.logical_state), )
        assert copy_plan.kv_block_pairs == ((checkpoint.frozen_block_id, seq.logical_blocks[2]), )

        block_trie.state_checkpoints.finish_forward_dispatch([seq], has_save_plan=False)

        assert not seq.prefix_cache.restore.is_selected
        assert checkpoint.pin_count == 0

    def test_reserve_prefill_save_batch_owns_partial_checkpoint_copy_pairs(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        state_manager = ssm_scheduler.state_manager
        block_size = ssm_scheduler.seq_meta.block_size
        seq = ssm_scheduler.add_session(0).add_sequence([1] * block_size * 2 + [2])
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        state_manager.allocate(seq)

        copy_plan = block_trie.state_checkpoints.reserve_prefill_save_batch([seq])
        checkpoint = seq.prefix_cache.pending_save.node.state_checkpoint

        assert copy_plan.state_pairs == ((seq.logical_state, checkpoint.slot), )
        assert copy_plan.kv_block_pairs == ((seq.logical_blocks[2], checkpoint.frozen_block_id), )

        block_trie.state_checkpoints.finish_forward_dispatch([seq], has_save_plan=True)

        assert checkpoint.published
        assert seq.prefix_cache.producer_save_pin.is_acquired
        block_trie.state_checkpoints.unpin_saves([seq])
        assert checkpoint.pin_count == 0

    def test_ssm_checkpoint_partial_tail_allocation_failure_rolls_back_state(self, ssm_cache_config,
                                                                             scheduler_config, seq_meta):
        ssm_cache_config.num_gpu_blocks = 3
        scheduler = Scheduler(scheduler_config=scheduler_config,
                              cache_config=ssm_cache_config,
                              seq_meta=seq_meta)
        block_size = scheduler.seq_meta.block_size
        seq = scheduler.add_session(0).add_sequence([1] * (block_size * 2 + 1))
        scheduler.block_manager.allocate(seq)
        scheduler.block_trie.allocate(seq)
        node = seq.prefix_cache.trie_cursor
        free_states = scheduler.state_manager.get_num_free_checkpoint()

        assert scheduler.block_manager.get_num_free_gpu_blocks() == 0
        assert scheduler.block_trie.state_checkpoints.reserve_save(seq) == -1
        assert seq.prefix_cache.pending_save.slot == -1
        assert node.state_checkpoint is None
        assert scheduler.state_manager.get_num_free_checkpoint() == free_states

    def test_ssm_checkpoint_replaces_partial_variant_at_same_anchor(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        seq = ssm_scheduler.add_session(0).add_sequence([1] * (block_size * 2 + 5))
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        first_step = block_size * 2 + 1
        second_step = block_size * 2 + 3

        first_state = block_trie.state_checkpoints.reserve_save(seq, step=first_step)
        node = seq.prefix_cache.pending_save.node
        assert block_trie.state_checkpoints.publish_save(seq)
        first_key = block_trie._checkpoint_index.make_node_key(node)
        frozen_block = node.state_checkpoint.frozen_block_id
        free_blocks = block_mgr.get_num_free_gpu_blocks()

        second_state = block_trie.state_checkpoints.reserve_save(seq, step=second_step)

        assert second_state == first_state
        assert first_key not in block_trie._checkpoint_index._buckets
        assert node.state_checkpoint.step == second_step
        assert node.state_checkpoint.frozen_block_id == frozen_block
        assert not node.state_checkpoint.published
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks

        assert block_trie.state_checkpoints.publish_save(seq)
        second_key = block_trie._checkpoint_index.make_node_key(node)
        assert second_key in block_trie._checkpoint_index._buckets

    def test_kv_pressure_evicts_unpinned_frozen_tail(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        seq = ssm_scheduler.add_session(0).add_sequence([1])
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        assert block_trie.state_checkpoints.reserve_save(seq) >= 0
        node = seq.prefix_cache.pending_save.node
        assert node.parent is None
        assert block_trie.state_checkpoints.publish_save(seq, pin_save=True)
        free_blocks = block_mgr.get_num_free_gpu_blocks()

        assert block_trie.evict(1) == 0
        assert node.state_checkpoint is not None
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks

        assert block_trie.state_checkpoints.unpin_save(seq)
        assert block_trie.evict(1) == 1
        assert node.state_checkpoint is None
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks + 1

    def test_ssm_checkpoint_save_skips_when_no_state_slot(self, ssm_cache_config, scheduler_config, seq_meta):
        cache_config = ssm_cache_config
        cache_config.num_state_caches = 1
        scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)
        block_mgr = scheduler.block_manager
        block_trie = scheduler.block_trie
        sess = scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)

        assert block_trie.state_checkpoints.reserve_save(seq) == -1
        assert seq.prefix_cache.pending_save.slot == -1

    def test_ssm_checkpoint_save_skips_duplicate_unpublished_node(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        token_ids = [1] * block_size * 2

        seq_a = ssm_scheduler.add_session(0).add_sequence(token_ids)
        block_mgr.allocate(seq_a)
        block_trie.allocate(seq_a)

        seq_b = ssm_scheduler.add_session(1).add_sequence(token_ids)
        block_mgr.allocate(seq_b)
        block_trie.allocate(seq_b)

        node = seq_a.prefix_cache.trie_cursor
        assert node is seq_b.prefix_cache.trie_cursor

        state_idx_a = block_trie.state_checkpoints.reserve_save(seq_a)
        state_idx_b = block_trie.state_checkpoints.reserve_save(seq_b)

        assert state_idx_a >= 0
        assert state_idx_b == -1
        assert node.state_checkpoint.slot == state_idx_a
        assert not node.state_checkpoint.published
        assert seq_a.prefix_cache.pending_save.slot == state_idx_a
        assert seq_a.prefix_cache.pending_save.node is node
        assert seq_b.prefix_cache.pending_save.slot == -1
        assert seq_b.prefix_cache.pending_save.node is None

        assert block_trie.state_checkpoints.publish_save(seq_a)
        matched = ssm_scheduler.add_session(2).add_sequence(token_ids + [2])
        block_trie.match(matched)
        assert matched.prefix_cache.restore.slot == state_idx_a
        assert matched.num_history_ids == block_size * 2

    def test_ssm_checkpoint_save_evicts_unpinned_state_only(self, ssm_cache_config, scheduler_config, seq_meta):
        cache_config = ssm_cache_config
        cache_config.prefix_cache_state_budget = 0
        cache_config.num_state_caches = 2
        cache_config.prefill_save_alignment = seq_meta.block_size
        scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)
        block_size = scheduler.seq_meta.block_size
        token_ids_a = [1] * block_size * 2
        token_ids_b = [2] * block_size * 2

        _, node_a, state_idx_a = self._add_published_ssm_checkpoint(scheduler, token_ids_a)
        seq_b = scheduler.add_session(99).add_sequence(token_ids_b)
        scheduler.block_manager.allocate(seq_b)
        scheduler.block_trie.allocate(seq_b)
        state_idx_b = scheduler.block_trie.state_checkpoints.reserve_save(seq_b)

        assert state_idx_b >= 0
        assert state_idx_b == state_idx_a
        assert node_a.state_checkpoint is None
        assert scheduler.state_manager.get_num_free_checkpoint() == 0

        assert scheduler.block_trie.state_checkpoints.publish_save(seq_b)

        seq_a = scheduler.add_session(100).add_sequence(token_ids_a + [3])
        scheduler.block_trie.match(seq_a)
        assert seq_a.prefix_cache.restore.slot == -1

        seq_b = scheduler.add_session(101).add_sequence(token_ids_b + [3])
        scheduler.block_trie.match(seq_b)
        assert seq_b.prefix_cache.restore.slot == state_idx_b

    def test_ssm_checkpoint_save_producer_pin_blocks_eviction_until_unpin(self, ssm_cache_config, scheduler_config,
                                                                          seq_meta):
        cache_config = ssm_cache_config
        cache_config.prefix_cache_state_budget = 0
        cache_config.num_state_caches = 2
        cache_config.prefill_save_alignment = seq_meta.block_size
        scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)
        block_size = scheduler.seq_meta.block_size
        token_ids_a = [1] * block_size * 2
        token_ids_b = [2] * block_size * 2

        seq_a = scheduler.add_session(0).add_sequence(token_ids_a)
        scheduler.block_manager.allocate(seq_a)
        scheduler.block_trie.allocate(seq_a)
        state_idx_a = scheduler.block_trie.state_checkpoints.reserve_save(seq_a)
        node_a = seq_a.prefix_cache.pending_save.node

        assert state_idx_a >= 0
        assert scheduler.block_trie.state_checkpoints.publish_save(seq_a, pin_save=True)
        assert node_a.state_checkpoint.published
        assert node_a.state_checkpoint.pin_count == 1

        matched = scheduler.add_session(1).add_sequence(token_ids_a + [3])
        scheduler.block_trie.match(matched)
        assert matched.prefix_cache.restore.slot == state_idx_a

        seq_b = scheduler.add_session(2).add_sequence(token_ids_b)
        scheduler.block_manager.allocate(seq_b)
        scheduler.block_trie.allocate(seq_b)

        assert scheduler.block_trie.state_checkpoints.reserve_save(seq_b) == -1
        assert node_a.state_checkpoint.slot == state_idx_a
        assert node_a.state_checkpoint.published
        assert node_a.state_checkpoint.pin_count == 1

        assert scheduler.block_trie.state_checkpoints.unpin_save(seq_a)
        assert node_a.state_checkpoint.pin_count == 0

        state_idx_b = scheduler.block_trie.state_checkpoints.reserve_save(seq_b)
        assert state_idx_b == state_idx_a
        assert node_a.state_checkpoint is None

    def test_ssm_checkpoint_state_eviction_skips_pinned_restore(self, ssm_cache_config, scheduler_config, seq_meta):
        cache_config = ssm_cache_config
        cache_config.prefix_cache_state_budget = 0
        cache_config.num_state_caches = 3
        cache_config.prefill_save_alignment = seq_meta.block_size
        scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)
        block_size = scheduler.seq_meta.block_size
        token_ids_a = [1] * block_size * 2
        token_ids_b = [2] * block_size * 2
        token_ids_c = [3] * block_size * 2

        _, node_a, state_idx_a = self._add_published_ssm_checkpoint(scheduler, token_ids_a)
        _, node_b, state_idx_b = self._add_published_ssm_checkpoint(scheduler, token_ids_b)

        seq_a = scheduler.add_session(100).add_sequence(token_ids_a + [4])
        scheduler.block_trie.match(seq_a)
        assert seq_a.prefix_cache.restore.slot == state_idx_a
        assert scheduler.block_trie.state_checkpoints.pin_restore(seq_a)
        assert node_a.state_checkpoint.pin_count == 1

        seq_c = scheduler.add_session(101).add_sequence(token_ids_c)
        scheduler.block_manager.allocate(seq_c)
        scheduler.block_trie.allocate(seq_c)
        state_idx_c = scheduler.block_trie.state_checkpoints.reserve_save(seq_c)

        assert state_idx_c >= 0
        assert node_a.state_checkpoint.slot == state_idx_a
        assert node_a.state_checkpoint.published
        assert node_b.state_checkpoint is None
        assert state_idx_c == state_idx_b

        assert scheduler.block_trie.state_checkpoints.unpin_restore(seq_a)
        assert node_a.state_checkpoint.pin_count == 0
        assert seq_a.prefix_cache.restore.slot == -1

    def test_evict_ssm_releases_state_checkpoint(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2 + [2]

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        node = seq.prefix_cache.trie_cursor
        block_trie.state_checkpoints._reserve_checkpoint(node, node.prefix_len)
        block_trie.state_checkpoints._publish_checkpoint(node, seq)
        assert node.state_checkpoint.exact_match_data is not None
        free_states = ssm_scheduler.state_manager.get_num_free_checkpoint()

        block_mgr.free(seq)
        seq.set_step(0)
        block_trie.evict(1)

        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states + 1
        assert node.state_checkpoint is None

    def test_evict_ssm_skips_pinned_state_checkpoint(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        sess = ssm_scheduler.add_session(0)
        block_size = sess.seq_meta.block_size
        token_ids = [1] * block_size * 2 + [2]

        seq = sess.add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        node = seq.prefix_cache.trie_cursor
        assert block_trie.state_checkpoints.reserve_save(seq, step=block_size * 2) >= 0
        assert block_trie.state_checkpoints.publish_save(seq, pin_save=True)
        assert node.state_checkpoint.published
        assert node.state_checkpoint.pin_count == 1
        free_states = ssm_scheduler.state_manager.get_num_free_checkpoint()

        block_mgr.free(seq)
        seq.set_step(0)

        assert block_trie.evict(1) == 0
        assert node in block_trie.leaves
        assert node.state_checkpoint.published
        assert node.state_checkpoint.pin_count == 1
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states

        assert block_trie.state_checkpoints.unpin_save(seq)
        assert block_trie.evict(1) == 1
        assert ssm_scheduler.state_manager.get_num_free_checkpoint() == free_states + 1

    def test_evicted_blocks_count_kv_pressure_frozen_block_once(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        # A 33-token checkpoint anchors at block 2 (32 tokens) and owns one
        # frozen partial block.
        token_ids = [1] * (block_size * 2 + 1)

        seq = ssm_scheduler.add_session(0).add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        assert block_trie.state_checkpoints.reserve_save(seq) >= 0
        node = seq.prefix_cache.pending_save.node
        assert block_trie.state_checkpoints.publish_save(seq, pin_save=True)
        assert node.state_checkpoint.frozen_block_id >= 0
        assert block_trie.num_evicted_blocks == 0

        assert block_trie.state_checkpoints.unpin_save(seq)
        assert block_trie.evict(1) == 1
        assert node.state_checkpoint is None
        # The frozen-block release is counted by the shared eviction loop, so
        # the KV-pressure path must not add it a second time.
        assert block_trie.num_evicted_blocks == 1

    @pytest.mark.parametrize(('pressure', 'end_session', 'expected_blocks'), [
        ('kv', True, 2),
        ('state', True, 2),
        ('state', False, 0),
    ])
    def test_evicted_blocks_count_released_private_pages(self, ssm_scheduler, pressure, end_session, expected_blocks):
        scheduler = ssm_scheduler
        scheduler.seq_meta.prefix_cache_save_prompt_tail = True
        block_size = scheduler.seq_meta.block_size
        manager = scheduler.block_manager
        trie = scheduler.block_trie
        prefix = [1] * (2 * block_size)
        seed = scheduler.add_session(0).add_sequence(prefix)
        manager.allocate(seed)
        trie.allocate(seed)
        scheduler.end_session(0)

        # Recompute the same prefix into private pages, then publish a checkpoint using both pages.
        seq = scheduler.add_session(1).add_sequence(prefix + [2] * block_size)
        manager.allocate(seq)
        trie.allocate(seq)
        assert trie.state_checkpoints.reserve_save(seq, step=3 * block_size) >= 0
        node = seq.prefix_cache.pending_save.node
        assert trie.state_checkpoints.publish_save(seq)
        assert len(node.state_checkpoint.private_blocks) == 2
        if end_session:
            scheduler.end_session(1)

        free_before = manager.get_num_free_gpu_blocks()
        assert trie.num_evicted_blocks == 0
        if pressure == 'kv':
            assert trie.evict(1) == 2
        else:
            assert trie.state_checkpoints.evict(1) == 1
        assert node.state_checkpoint is None
        assert manager.get_num_free_gpu_blocks() - free_before == expected_blocks
        assert trie.num_evicted_blocks == expected_blocks

    def test_evicted_blocks_ignores_discarded_save(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        token_ids = [1] * (block_size * 2 + 1)

        seq = ssm_scheduler.add_session(0).add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        assert block_trie.state_checkpoints.reserve_save(seq) >= 0
        node = seq.prefix_cache.pending_save.node
        assert node.state_checkpoint.frozen_block_id >= 0
        free_blocks = block_mgr.get_num_free_gpu_blocks()

        assert block_trie.state_checkpoints.discard_save(seq)

        # Discarding an unpublished reservation returns the frozen block but
        # reclaims no cached prefix, so it is not an eviction.
        assert block_mgr.get_num_free_gpu_blocks() == free_blocks + 1
        assert block_trie.num_evicted_blocks == 0

    def test_evicted_blocks_ignores_cleared_trie(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        token_ids = [1] * (block_size * 2 + 1)

        seq = ssm_scheduler.add_session(0).add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        assert block_trie.state_checkpoints.reserve_save(seq) >= 0
        node = seq.prefix_cache.pending_save.node
        assert block_trie.state_checkpoints.publish_save(seq)
        assert node.state_checkpoint.frozen_block_id >= 0
        free_blocks = block_mgr.get_num_free_gpu_blocks()

        ssm_scheduler.end_session(0)
        block_trie.clear()

        # The frozen tail comes back with the trie, but nothing was evicted.
        assert block_mgr.get_num_free_gpu_blocks() > free_blocks
        assert block_trie.num_evicted_blocks == 0

    def test_evicted_blocks_ignores_replaced_checkpoint(self, ssm_scheduler):
        block_mgr = ssm_scheduler.block_manager
        block_trie = ssm_scheduler.block_trie
        block_size = ssm_scheduler.seq_meta.block_size
        token_ids = [1] * (block_size * 2 + 1)

        seq = ssm_scheduler.add_session(0).add_sequence(token_ids)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        assert block_trie.state_checkpoints.reserve_save(seq, step=block_size * 2 + 1) >= 0
        node = seq.prefix_cache.pending_save.node
        checkpoint = node.state_checkpoint
        assert block_trie.state_checkpoints.publish_save(seq)
        assert checkpoint.frozen_block_id >= 0

        # Replacing the partial checkpoint with an aligned one frees its frozen
        # tail, but nothing was evicted.
        assert block_trie.state_checkpoints.reserve_save(seq, step=block_size * 2) >= 0
        assert node.state_checkpoint is checkpoint
        assert checkpoint.frozen_block_id < 0
        assert block_trie.num_evicted_blocks == 0

    @pytest.mark.parametrize('pressure_path', ['runtime', 'checkpoint'])
    def test_evicted_blocks_count_state_pressure_frozen_block(self, ssm_cache_config, scheduler_config, seq_meta,
                                                              pressure_path):
        cache_config = ssm_cache_config
        cache_config.prefix_cache_state_budget = 0
        # One allocatable state row: the first checkpoint consumes it, so both
        # state-pressure paths must evict that checkpoint to keep going.
        cache_config.num_state_caches = 2
        scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)
        # The 33-token checkpoint below is intentionally not aligned to the
        # long-context save stride; only the state-pressure accounting matters.
        scheduler.seq_meta.prefill_save_alignment = 0
        block_size = scheduler.seq_meta.block_size

        seq_a = scheduler.add_session(0).add_sequence([1] * (block_size + 1))
        scheduler.block_manager.allocate(seq_a)
        scheduler.block_trie.allocate(seq_a)
        assert scheduler.block_trie.state_checkpoints.reserve_save(seq_a) >= 0
        node_a = seq_a.prefix_cache.pending_save.node
        assert scheduler.block_trie.state_checkpoints.publish_save(seq_a)
        assert node_a.state_checkpoint.frozen_block_id >= 0
        assert scheduler.block_trie.num_evicted_blocks == 0

        if pressure_path == 'runtime':
            assert scheduler.state_manager.get_num_free_runtime() == 0
            assert scheduler.block_trie.state_checkpoints.make_runtime_state_available()
        else:
            seq_b = scheduler.add_session(1).add_sequence([2] * (block_size + 1))
            scheduler.block_manager.allocate(seq_b)
            scheduler.block_trie.allocate(seq_b)
            assert scheduler.state_manager.get_num_free_checkpoint() == 0
            assert scheduler.block_trie.state_checkpoints.reserve_save(seq_b) >= 0

        assert node_a.state_checkpoint is None
        assert scheduler.block_trie.num_evicted_blocks == 1
