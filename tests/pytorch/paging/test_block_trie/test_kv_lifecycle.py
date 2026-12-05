import numpy as np

from lmdeploy.pytorch.paging.block_trie.node import NodeStateCheckpoint


def test_evict(block_trie, scheduler, num_gpu_blocks):
    block_mgr = scheduler.block_manager
    sess = scheduler.add_session(0)
    block_size = sess.seq_meta.block_size
    token_ids = ([1] * block_size * (num_gpu_blocks - 1))
    token_ids += [2] * (block_size // 2)
    seq = sess.add_sequence(token_ids)
    block_mgr.allocate(seq)
    block_trie.allocate(seq)
    assert block_mgr.get_num_free_gpu_blocks() == 0

    # Release the sequence refs, leaving the trie as sole block owner.
    block_mgr.free(seq)
    seq.set_step(0)
    assert block_mgr.get_num_free_gpu_blocks() == 1

    leaf = next(iter(block_trie.leaves))
    block_trie.evict(4)
    new_leaf = next(iter(block_trie.leaves))
    assert leaf != new_leaf
    assert block_mgr.get_num_free_gpu_blocks() == 5


def test_evict_prunes_stale_non_leaf_entry(block_trie, scheduler, num_gpu_blocks):
    block_mgr = scheduler.block_manager
    allocator = block_trie.allocator
    sess = scheduler.add_session(0)
    block_size = sess.seq_meta.block_size
    token_ids = [1] * block_size + [2] * block_size
    seq = sess.add_sequence(token_ids)

    block_mgr.allocate(seq)
    block_trie.allocate(seq)
    leaf = seq.prefix_cache.trie_cursor
    parent = leaf.parent
    assert parent.parent is not None
    assert leaf in block_trie.leaves
    assert parent not in block_trie.leaves

    block_trie.leaves.add(parent)
    allocator._log_mem.access_time[leaf.block_id] = 0
    allocator._log_mem.access_time[parent.block_id] = 1
    block_mgr.free(seq)
    seq.set_step(0)

    assert block_trie.evict(2) == 2
    assert len(block_trie.leaves) == 0
    assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks


def test_pressure_reclaims_shadowed_prefix_without_moving_runtime_pages(ssm_scheduler, block_size):
    scheduler = ssm_scheduler
    scheduler.seq_meta.prefix_cache_save_prompt_tail = True
    trie = scheduler.block_trie
    manager = scheduler.block_manager
    prefix = [1] * (2 * block_size)
    seed = scheduler.add_session(0).add_sequence(prefix)
    manager.allocate(seed)
    trie.allocate(seed)
    manager.free(seed)

    seq = scheduler.add_session(1).add_sequence(prefix + [2] * block_size)
    manager.allocate(seq)
    trie.allocate(seq)
    pages = seq.logical_blocks[:3].copy()
    leaf = seq.prefix_cache.trie_cursor
    assert set(seq.prefix_cache.recompute_overlap.trie_block_map) == {0, 1}
    # A second producer can follow the same identity while owning private KV throughout.
    other = scheduler.add_session(2).add_sequence(prefix + [2] * block_size)
    manager.allocate(other)
    trie.allocate(other)
    other_pages = other.logical_blocks[:3].copy()
    assert other.prefix_cache.trie_cursor is leaf
    assert np.all(other_pages != pages)
    other.set_step(3 * block_size - 1)
    assert trie.evict(2) == 0
    free = manager.get_num_free_gpu_blocks()

    # An additional reader or insufficient reclaimable space must leave the path intact.
    ref = np.array([leaf.block_id])
    trie.allocator.add_ref_count(ref, 1)
    assert trie.evict_recompute_overlap(seq, 2) == 0
    trie.allocator.free(ref)
    leaf.parent.state_checkpoint = NodeStateCheckpoint(slot=-1, step=2 * block_size, published=True, pin_count=1)
    assert trie.evict_recompute_overlap(seq, 2) == 0
    leaf.parent.state_checkpoint = None
    assert trie.evict_recompute_overlap(seq, 3) == 0
    assert leaf.is_attached() and manager.get_num_free_gpu_blocks() == free
    assert trie.num_evicted_blocks == 0

    assert trie.evict_recompute_overlap(seq, 2) == 2
    assert manager.get_num_free_gpu_blocks() == free + 2
    assert trie.num_evicted_blocks == 2
    assert not leaf.is_attached() and not seq.prefix_cache.recompute_overlap.trie_block_map
    trie.allocate(seq)
    np.testing.assert_array_equal(seq.logical_blocks[:3], pages)
    np.testing.assert_array_equal(trie.allocator.get_ref_count(pages), [2, 2, 2])
    trie.allocate(other)
    np.testing.assert_array_equal(other.logical_blocks[:3], other_pages)
    assert other.prefix_cache.trie_cursor is seq.prefix_cache.trie_cursor
