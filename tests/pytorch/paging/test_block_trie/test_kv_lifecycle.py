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


def test_evict_lazy_heap_respects_updated_access_time(block_trie, scheduler):
    block_mgr = scheduler.block_manager
    allocator = block_trie.allocator
    block_size = scheduler.cache_config.block_size

    seqs = []
    leaves = []
    for sid in (1, 2, 3):
        seq = scheduler.add_session(sid).add_sequence([sid] * block_size)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        seqs.append(seq)
        leaves.append(seq.prefix_cache.trie_cursor)

    # Refresh the oldest leaf so eviction must skip its stale heap entry and
    # pick the true least-recently-used leaf instead.
    base_ts = float(allocator.get_access_time(leaves[0].block_id))
    allocator._log_mem.access_time[leaves[0].block_id] = int(base_ts) + 100
    allocator._log_mem.access_time[leaves[1].block_id] = int(base_ts) + 10
    allocator._log_mem.access_time[leaves[2].block_id] = int(base_ts) + 20

    for seq in seqs:
        block_mgr.free(seq)
        seq.set_step(0)

    assert block_trie.evict(1) == 1
    assert leaves[1] not in block_trie.leaves
    assert leaves[0] in block_trie.leaves
    assert leaves[2] in block_trie.leaves


def test_evict_lazy_heap_defers_busy_leaf_until_released(block_trie, scheduler):
    block_mgr = scheduler.block_manager
    allocator = block_trie.allocator
    block_size = scheduler.cache_config.block_size

    busy_seq = scheduler.add_session(1).add_sequence([1] * block_size)
    idle_seq = scheduler.add_session(2).add_sequence([2] * block_size)
    for seq in (busy_seq, idle_seq):
        block_mgr.allocate(seq)
        block_trie.allocate(seq)

    busy_leaf = busy_seq.prefix_cache.trie_cursor
    idle_leaf = idle_seq.prefix_cache.trie_cursor
    base_ts = int(allocator.get_access_time(idle_leaf.block_id))
    allocator._log_mem.access_time[busy_leaf.block_id] = base_ts + 1
    allocator._log_mem.access_time[idle_leaf.block_id] = base_ts + 2

    # Release only idle_seq first: busy_leaf has ref_count == 2 and must be
    # deferred rather than dropped from the eviction heap.
    block_mgr.free(idle_seq)
    idle_seq.set_step(0)
    assert block_trie.evict(1) == 1
    assert idle_leaf not in block_trie.leaves
    assert busy_leaf in block_trie.leaves

    # Once busy_seq releases its reference, busy_leaf is still evictable.
    block_mgr.free(busy_seq)
    busy_seq.set_step(0)
    assert block_trie.evict(1) == 1
    assert busy_leaf not in block_trie.leaves


def test_evict_examines_only_freed_leaves(block_trie, scheduler, monkeypatch):
    block_mgr = scheduler.block_manager
    block_size = scheduler.cache_config.block_size

    for sid in range(1, 7):
        seq = scheduler.add_session(sid).add_sequence([sid] * block_size)
        block_mgr.allocate(seq)
        block_trie.allocate(seq)
        block_mgr.free(seq)
        seq.set_step(0)

    examined = 0
    lifecycle = block_trie._kv_lifecycle
    orig_check = lifecycle._is_leaf_eviction_candidate

    def counted_check(node):
        nonlocal examined
        examined += 1
        return orig_check(node)

    monkeypatch.setattr(lifecycle, '_is_leaf_eviction_candidate', counted_check)
    assert block_trie.evict(1) == 1
    assert examined == 1
