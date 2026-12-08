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


def test_referenced_tail_does_not_strand_unused_prefix(block_trie, scheduler):
    """Recompute may own a cached tail but use fresh blocks for its prefix."""
    import numpy as np
    bm = scheduler.block_manager
    seq = scheduler.add_session(71).add_sequence([1] * (4 * block_trie.block_size))
    bm.allocate(seq)
    block_trie.allocate(seq)
    tail = seq.logical_blocks.get_real_blocks()[2:].copy()
    # Replace the producer with an owner of just the tail: earlier blocks
    # have private recompute copies and need no reference to the cached prefix.
    block_trie.allocator.add_ref_count(tail, 1)
    bm.free(seq)
    before = bm.get_num_free_gpu_blocks()
    assert block_trie.evict(2) == 2
    assert bm.get_num_free_gpu_blocks() == before + 2
    # Dropping trie references must not release the active request's tail.
    assert np.all(block_trie.allocator.get_ref_count(tail) == 1)


def test_shared_leaf_is_not_counted_as_freed_memory(block_trie, scheduler):
    seq = scheduler.add_session(72).add_sequence([1] * (2 * block_trie.block_size))
    scheduler.block_manager.allocate(seq)
    block_trie.allocate(seq)
    before = scheduler.block_manager.get_num_free_gpu_blocks()
    blocks = seq.logical_blocks.get_real_blocks().copy()
    assert block_trie.evict(1) == 0
    assert scheduler.block_manager.get_num_free_gpu_blocks() == before
    assert (block_trie.allocator.get_ref_count(blocks) == 1).all()
    # A request's cursor may now be detached; normal allocation must recover.
    block_trie.allocate(seq)
    assert seq.prefix_cache.trie_cursor.is_attached()
    assert (seq.logical_blocks.get_real_blocks() == blocks).all()


def test_referenced_leaf_pruning_preserves_checkpoint_pin(block_trie, scheduler):
    from lmdeploy.pytorch.paging.block_trie.node import NodeStateCheckpoint
    seq = scheduler.add_session(73).add_sequence([1] * (2 * block_trie.block_size))
    scheduler.block_manager.allocate(seq)
    block_trie.allocate(seq)
    leaf = seq.prefix_cache.trie_cursor
    leaf.state_checkpoint = NodeStateCheckpoint(slot=-1, step=leaf.prefix_len, pin_count=1)
    before = scheduler.block_manager.get_num_free_gpu_blocks()
    assert block_trie.evict(1) == 0
    assert leaf.is_attached() and leaf.state_checkpoint.pin_count == 1
    assert scheduler.block_manager.get_num_free_gpu_blocks() == before
