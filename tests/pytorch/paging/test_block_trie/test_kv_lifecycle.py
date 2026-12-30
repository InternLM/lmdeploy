import pytest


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


@pytest.mark.parametrize('checkpoint', [False, True])
def test_referenced_tail_does_not_strand_unused_prefix(block_trie, scheduler, checkpoint):
    """Recompute may own a cached tail but use fresh blocks for its prefix."""
    import numpy as np
    bm = scheduler.block_manager
    seq = scheduler.add_session(71).add_sequence([1] * (4 * block_trie.block_size))
    bm.allocate(seq)
    block_trie.allocate(seq)
    if checkpoint:
        from lmdeploy.pytorch.paging.block_trie.node import NodeStateCheckpoint
        leaf = seq.prefix_cache.trie_cursor
        leaf.state_checkpoint = NodeStateCheckpoint(slot=-1, step=leaf.prefix_len)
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


def test_receive_counts_shared_parent_once(scheduler, block_size, num_gpu_blocks):
    manager = scheduler.block_manager
    trie = scheduler.block_trie
    readers = []
    for key in (1, 2):
        seq = scheduler.add_session(key).add_sequence([0] * block_size + [key] * block_size)
        manager.allocate(seq)
        trie.allocate(seq)
        readers.append(seq)
    assert len(trie.leaves) == 2
    assert manager.get_num_free_gpu_blocks() == num_gpu_blocks - 3
    incoming = scheduler.add_session(3).add_sequence([9] * (num_gpu_blocks * block_size))
    admit = scheduler.eviction_helper.try_make_capacity_for
    # Neither a remaining reader nor the second path through the parent
    # can supply a fourth page.
    assert not admit(incoming, readers[:1], 0, require_all_blocks=True)
    assert not admit(incoming, readers, 1, require_all_blocks=True)
    assert all(seq.num_blocks == 2 for seq in readers)
    assert trie.num_evicted_blocks == 0
    assert admit(incoming, readers, 0, require_all_blocks=True)
    assert trie.num_evicted_blocks == 3
    assert manager.get_num_free_gpu_blocks() == num_gpu_blocks


def test_receive_preserves_frozen_tail_and_pinned_leaf(ssm_scheduler, block_size, num_gpu_blocks):
    manager = ssm_scheduler.block_manager
    trie = ssm_scheduler.block_trie
    owner = trie.state_checkpoints
    producer = ssm_scheduler.add_session(1).add_sequence([1] * (block_size + 1))
    manager.allocate(producer)
    trie.allocate(producer)
    assert owner.reserve_save(producer) >= 0
    assert owner.publish_save(producer, pin_save=True)
    manager.free(producer)
    leaf, = trie.leaves
    checkpoint = leaf.state_checkpoint
    assert checkpoint.frozen_block_id >= 0
    assert manager.get_num_free_gpu_blocks() == num_gpu_blocks - 2

    incoming = ssm_scheduler.add_session(2).add_sequence([2] * (num_gpu_blocks * block_size))
    admit = ssm_scheduler.eviction_helper.try_make_capacity_for
    assert not admit(incoming, [], 0, require_all_blocks=True)
    assert owner.unpin_save(producer)
    assert not admit(incoming, [], 1, require_all_blocks=True)
    assert leaf.state_checkpoint is checkpoint and leaf.is_attached()
    assert trie.num_evicted_blocks == 0
    assert admit(incoming, [], 0, require_all_blocks=True)
    assert trie.num_evicted_blocks == 2
    assert manager.get_num_free_gpu_blocks() == num_gpu_blocks
