# yapf: disable
import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.messages import MessageStatus, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.block_manager.base_block_manager import LogicalAllocator
from lmdeploy.pytorch.paging.scheduler import Scheduler

# yapf: enable


class TestAllocator:

    @pytest.fixture
    def num_gpu_blocks(self):
        yield 16

    @pytest.fixture
    def num_cpu_blocks(self):
        yield 4

    @pytest.fixture
    def allocator(self, num_cpu_blocks, num_gpu_blocks):
        yield LogicalAllocator(num_cpu_blocks, num_gpu_blocks)

    def test_alloc(self, allocator, num_cpu_blocks, num_gpu_blocks):

        # initialize
        num_blocks = num_cpu_blocks + num_gpu_blocks
        gpu_allocator = allocator.get_phy_allocator('gpu')
        cpu_allocator = allocator.get_phy_allocator('cpu')
        assert allocator.get_num_free_blocks() == num_blocks
        assert cpu_allocator.get_num_free_blocks() == num_cpu_blocks
        assert gpu_allocator.get_num_free_blocks() == num_gpu_blocks

        # test allocate
        block_size = 4
        blocks = allocator.allocate(block_size, 'gpu')
        assert len(blocks) == block_size
        assert allocator.get_num_free_blocks() == num_blocks - block_size
        assert gpu_allocator.get_num_free_blocks() == num_gpu_blocks - block_size

        # test free
        allocator.add_ref_count(blocks, 1)
        allocator.free(blocks)
        assert allocator.get_num_free_blocks() == num_blocks - block_size
        allocator.free(blocks)
        assert allocator.get_num_free_blocks() == num_blocks
        assert gpu_allocator.get_num_free_blocks() == num_gpu_blocks
        assert cpu_allocator.get_num_free_blocks() == num_cpu_blocks

    def test_full(self, allocator, num_cpu_blocks, num_gpu_blocks):

        num_blocks = num_cpu_blocks + num_gpu_blocks
        gpu_allocator = allocator.get_phy_allocator('gpu')
        cpu_allocator = allocator.get_phy_allocator('cpu')

        # no free blocks
        gpu_block_size = num_gpu_blocks
        gpu_blocks = allocator.allocate(gpu_block_size, 'gpu')
        cpu_block_size = num_cpu_blocks
        cpu_blocks = allocator.allocate(cpu_block_size, 'cpu')
        assert cpu_allocator.get_num_free_blocks() == 0
        assert gpu_allocator.get_num_free_blocks() == 0
        with pytest.raises(MemoryError):
            allocator.allocate(1, 'gpu')
        allocator.free(gpu_blocks)
        allocator.free(cpu_blocks)
        assert allocator.get_num_free_blocks() == num_blocks
        assert gpu_allocator.get_num_free_blocks() == num_gpu_blocks
        assert cpu_allocator.get_num_free_blocks() == num_cpu_blocks


class TestDefaultBlockManager:

    @pytest.fixture
    def block_size(self):
        yield 16

    @pytest.fixture
    def num_cpu_blocks(self):
        yield 4

    @pytest.fixture
    def num_gpu_blocks(self):
        yield 4

    @pytest.fixture
    def max_batch_size(self):
        yield 4

    @pytest.fixture
    def cache_config(self, block_size, num_cpu_blocks, num_gpu_blocks, max_batch_size):
        yield CacheConfig(max_batches=max_batch_size,
                          block_size=block_size,
                          num_cpu_blocks=num_cpu_blocks,
                          num_gpu_blocks=num_gpu_blocks)

    @pytest.fixture
    def scheduler_config(self, max_batch_size):
        yield SchedulerConfig(max_batches=max_batch_size,
                              max_session_len=128,
                              max_request_output_len=64,
                              eviction_type='recompute')

    @pytest.fixture
    def seq_meta(self, block_size):
        from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
        strategy = ARSequenceStrategy()
        yield SequenceMeta(block_size, strategy=strategy)

    @pytest.fixture
    def scheduler(self, cache_config, scheduler_config, seq_meta):
        yield Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    @pytest.fixture
    def block_mgr(self, scheduler):
        yield scheduler.block_manager

    def test_alloc(self, scheduler, block_mgr, num_gpu_blocks):
        sess = scheduler.add_session(0)
        block_size = sess.seq_meta.block_size

        # test alloc
        token_ids = torch.tensor([1])
        msg = sess.add_sequence(token_ids)
        assert block_mgr.can_allocate(msg)
        block_mgr.allocate(msg)
        block_table = block_mgr.get_block_table(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 1
        assert block_table is not None
        assert len(block_table) == 1

        # test free
        block_mgr.free(msg)
        block_table = block_mgr.get_block_table(msg)
        assert block_table is None or len(block_table) == 0
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks

        # alloc over limit
        token_ids = torch.zeros((num_gpu_blocks * block_size + 1, ), dtype=torch.int64)
        msg = sess.add_sequence(token_ids)
        assert not block_mgr.can_allocate(msg)

    def test_resolve_gpu_block_offsets(self, block_mgr):
        allocator = block_mgr.allocator
        logical_ids = allocator.allocate(3, 'gpu')
        expected = allocator.get_physical_blocks(logical_ids)

        block_offsets = block_mgr.resolve_gpu_block_offsets(logical_ids[[0, 2, 0]])

        assert np.array_equal(block_offsets, expected[[0, 2, 0]])

    def test_resolve_gpu_block_offsets_rejects_unavailable_blocks(self, block_mgr):
        num_logical_blocks = block_mgr.num_gpu_blocks + block_mgr.num_cpu_blocks
        with pytest.raises(ValueError, match='out-of-range'):
            block_mgr.resolve_gpu_block_offsets(np.array([-1, num_logical_blocks]))
        with pytest.raises(ValueError, match='unallocated'):
            block_mgr.resolve_gpu_block_offsets(np.array([0]))

        cpu_ids = block_mgr.allocator.allocate(1, 'cpu')
        with pytest.raises(ValueError, match='not GPU-resident'):
            block_mgr.resolve_gpu_block_offsets(cpu_ids)

    def test_num_required_blocks(self, scheduler, block_mgr):
        from lmdeploy.pytorch.messages import InputEmbeddings
        sess = scheduler.add_session(0)
        block_size = sess.seq_meta.block_size

        token_ids = torch.tensor([1])
        msg = sess.add_sequence(token_ids)
        num_required = block_mgr.num_required_blocks(msg)
        assert num_required == 1

        embedding = InputEmbeddings(None, 0, block_size * 2)
        msg = sess.add_sequence(token_ids, input_embeddings=[embedding])
        num_required = block_mgr.num_required_blocks(msg)
        assert num_required == 1

        token_ids = torch.tensor([1] * block_size * 3)
        embedding = InputEmbeddings(None, 0, block_size * 2)
        msg = sess.add_sequence(token_ids, input_embeddings=[embedding])
        num_required = block_mgr.num_required_blocks(msg)
        assert num_required == 3

    def test_append_slot(self, scheduler, block_mgr, num_gpu_blocks):
        sess = scheduler.add_session(0)
        block_size = sess.seq_meta.block_size

        # test append
        token_ids = torch.tensor([1])
        msg = sess.add_sequence(token_ids)
        block_mgr.allocate(msg)
        block_table = block_mgr.get_block_table(msg)
        assert len(block_table) == 1

        # no new logical block
        msg.update_token_ids(torch.tensor([1] * (block_size - 1)))
        assert block_mgr.can_allocate(msg)
        block_mgr.allocate(msg)
        block_table = block_mgr.get_block_table(msg)
        assert len(block_table) == 1
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 1

        # with new logical block
        msg.update_token_ids(torch.tensor([1]))
        block_mgr.allocate(msg)
        block_table = block_mgr.get_block_table(msg)
        assert len(block_table) == 2
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 2

    def test_swap(self, scheduler, block_mgr, num_gpu_blocks):
        sess = scheduler.add_session(0)
        block_size = sess.seq_meta.block_size

        token_ids = torch.tensor([1] * (block_size + 1))
        msg = sess.add_sequence(token_ids)
        block_mgr.allocate(msg)

        old_phy_blocks = block_mgr.get_block_table(msg)
        success, swap_map = block_mgr.try_swap_out(msg)
        new_phy_blocks = block_mgr.get_block_table(msg)
        assert success
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks
        assert block_mgr.get_num_free_cpu_blocks() == num_gpu_blocks - 2
        assert len(swap_map) == 2
        for block_id in old_phy_blocks:
            assert block_id in swap_map
        for block_id in new_phy_blocks:
            assert block_id - num_gpu_blocks in swap_map.values()

        old_phy_blocks = block_mgr.get_block_table(msg)
        success, swap_map = block_mgr.try_swap_in(msg)
        new_phy_blocks = block_mgr.get_block_table(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 2
        assert block_mgr.get_num_free_cpu_blocks() == num_gpu_blocks
        assert len(swap_map) == 2
        for block_id in old_phy_blocks:
            assert block_id - num_gpu_blocks in swap_map
        for block_id in new_phy_blocks:
            assert block_id in swap_map.values()

        success, swap_map = block_mgr.try_swap_out(msg)
        assert success
        token_ids = torch.tensor([1] * (block_size * 4))
        msg_full = sess.add_sequence(token_ids)
        block_mgr.allocate(msg_full)
        success, swap_map = block_mgr.try_swap_out(msg)
        assert not success


class TestWindowBlockManager:

    @pytest.fixture
    def window_size(self):
        yield 32

    @pytest.fixture
    def block_size(self):
        yield 16

    @pytest.fixture
    def num_cpu_blocks(self):
        yield 4

    @pytest.fixture
    def num_gpu_blocks(self):
        yield 4

    @pytest.fixture
    def max_batch_size(self):
        yield 4

    @pytest.fixture
    def cache_config(self, block_size, num_cpu_blocks, num_gpu_blocks, max_batch_size, window_size):
        yield CacheConfig(max_batches=max_batch_size,
                          block_size=block_size,
                          num_cpu_blocks=num_cpu_blocks,
                          num_gpu_blocks=num_gpu_blocks,
                          window_size=window_size)

    @pytest.fixture
    def scheduler_config(self, max_batch_size):
        yield SchedulerConfig(max_batches=max_batch_size,
                              max_session_len=128,
                              max_request_output_len=64,
                              eviction_type='recompute')

    @pytest.fixture
    def seq_meta(self, block_size):
        from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
        strategy = ARSequenceStrategy()
        yield SequenceMeta(block_size, strategy=strategy)

    @pytest.fixture
    def scheduler(self, cache_config, scheduler_config, seq_meta):
        yield Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    @pytest.fixture
    def block_mgr(self, scheduler):
        yield scheduler.block_manager

    def test_alloc(self, scheduler, block_mgr, num_gpu_blocks):
        sess = scheduler.add_session(0)
        block_size = sess.seq_meta.block_size

        # test alloc
        token_ids = torch.tensor([1])
        msg = sess.add_sequence(token_ids)
        assert block_mgr.can_allocate(msg)
        block_mgr.allocate(msg)
        block_table = block_mgr.get_block_table(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 1
        assert block_table is not None
        assert len(block_table) == 1

        # test free
        block_mgr.free(msg)
        block_table = block_mgr.get_block_table(msg)
        assert block_table is None or len(block_table) == 0
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks

        # alloc over limit
        token_ids = torch.zeros((num_gpu_blocks * block_size + 1, ), dtype=torch.int64)
        msg = sess.add_sequence(token_ids)
        assert not block_mgr.can_allocate(msg)

    def test_win_alloc(self, scheduler, block_mgr, num_gpu_blocks, window_size):
        sess = scheduler.add_session(0)

        # 2 win block
        token_ids = torch.tensor([1] * window_size)
        msg = sess.add_sequence(token_ids)
        block_mgr.allocate(msg)
        msg.update_token_ids(torch.tensor([1]))
        block_mgr.allocate(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 3
        block_table = block_mgr.get_block_table(msg)
        assert block_table is None or len(block_table) == 3
        block_mgr.free(msg)

        # 3 win block
        token_ids = torch.tensor([1] * (window_size + 2))
        msg = sess.add_sequence(token_ids)
        block_mgr.allocate(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 3
        msg.update_token_ids(torch.tensor([1]))
        block_mgr.allocate(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 3
        block_table = block_mgr.get_block_table(msg)
        assert block_table is None or len(block_table) == 3
        block_mgr.free(msg)

        # not full win
        token_ids = torch.tensor([1] * (window_size - 2))
        msg = sess.add_sequence(token_ids)
        block_mgr.allocate(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 2
        msg.update_token_ids(torch.tensor([1]))
        block_mgr.allocate(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 2
        block_table = block_mgr.get_block_table(msg)
        assert block_table is None or len(block_table) == 2
        block_mgr.free(msg)

    def test_win_alloc_respects_kv_token_limit(self, scheduler, block_mgr, num_gpu_blocks, window_size):
        sess = scheduler.add_session(0)
        block_size = sess.seq_meta.block_size

        token_ids = torch.tensor([1] * (window_size * 3))
        msg = sess.add_sequence(token_ids)

        msg.kv_token_limit = window_size
        block_mgr.allocate(msg)
        assert len(block_mgr.get_block_table(msg)) == 2
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 2

        msg.set_step(window_size)
        msg.kv_token_limit = window_size + block_size
        block_mgr.allocate(msg)
        assert len(block_mgr.get_block_table(msg)) == 3
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 3

        msg.set_step(window_size + block_size)
        msg.kv_token_limit = window_size + block_size * 2
        assert block_mgr.num_required_blocks(msg) == 1
        block_mgr.allocate(msg)
        assert len(block_mgr.get_block_table(msg)) == 3
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks - 3
        assert msg.num_ignored_history == block_size

    @staticmethod
    def _build_window_scheduler(
        *,
        num_gpu_blocks: int,
        window_size: int,
        block_size: int = 16,
        max_prefill_token_num: int = 128,
        max_session_len: int = 256,
    ):
        """Build a real Scheduler configured with WindowBlockManager."""
        from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

        cache_config = CacheConfig(
            max_batches=4,
            block_size=block_size,
            num_cpu_blocks=4,
            num_gpu_blocks=num_gpu_blocks,
            window_size=window_size,
            max_prefill_token_num=max_prefill_token_num,
        )
        scheduler_config = SchedulerConfig(
            max_batches=4,
            max_session_len=max_session_len,
            max_request_output_len=64,
            eviction_type='recompute',
        )
        seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
        return Scheduler(
            scheduler_config=scheduler_config,
            cache_config=cache_config,
            seq_meta=seq_meta,
        )

    @pytest.mark.parametrize(
        ('num_gpu_blocks', 'prompt_blocks', 'next_blocks', 'expected_drop'),
        [
            (5, 5, 2, 3),  # D=3, R=2, free=0 (0 < R < D < 2R)
            (6, 6, 3, 4),  # D=4, R=3, free=0 (0 < R < D < 2R)
            (5, 5, 1, 3),  # D=3, R=1, free=0 (D >= 2R > 0)
        ],
    )
    def test_win_alloc_reuses_dropped_blocks_when_drop_exceeds_required(
        self,
        num_gpu_blocks,
        prompt_blocks,
        next_blocks,
        expected_drop,
    ):
        """Reuse dropped blocks without OOM or leaks when 0 < R < D < 2R."""
        block_size = 16
        window_size = 32
        scheduler = self._build_window_scheduler(
            num_gpu_blocks=num_gpu_blocks,
            window_size=window_size,
            block_size=block_size,
        )
        block_mgr = scheduler.block_manager
        sess = scheduler.add_session(0)

        msg = sess.add_sequence(torch.ones((prompt_blocks * block_size, ), dtype=torch.int64))
        block_mgr.allocate(msg)
        assert block_mgr.get_num_free_gpu_blocks() == 0
        old_blocks = block_mgr.get_block_table(msg).copy()

        msg.update_token_ids(
            torch.ones((next_blocks * block_size, ), dtype=torch.int64),
            mode=UpdateTokenMode.PREFILL,
        )
        assert block_mgr.num_required_blocks(msg) == next_blocks
        assert block_mgr.can_allocate(msg)
        block_mgr.allocate(msg)

        new_blocks = block_mgr.get_block_table(msg)
        retained_blocks = prompt_blocks - expected_drop
        assert msg.num_ignored_history == expected_drop * block_size
        assert len(new_blocks) == retained_blocks + next_blocks
        assert np.array_equal(new_blocks[:retained_blocks], old_blocks[expected_drop:])
        assert np.array_equal(new_blocks[retained_blocks:], old_blocks[:next_blocks])
        assert block_mgr.get_num_free_gpu_blocks() == expected_drop - next_blocks

        block_mgr.free(msg)
        assert block_mgr.get_num_free_gpu_blocks() == num_gpu_blocks

    def test_win_alloc_preserves_window_blocks_with_prealloc(self):
        """Trailing preallocated blocks must not evict live window blocks."""
        block_size = 16
        window_size = 32
        prealloc_size = 16
        scheduler = self._build_window_scheduler(
            num_gpu_blocks=6,
            window_size=window_size,
            block_size=block_size,
        )
        block_mgr = scheduler.block_manager
        sess = scheduler.add_session(0)

        # Prompt of 34 tokens with prealloc_size=16 allocates 4 blocks
        # (blocks 0..2 for history plus trailing prealloc block 3).
        msg = sess.add_sequence(torch.ones((34, ), dtype=torch.int64))
        block_mgr.allocate(msg, prealloc_size=prealloc_size)
        initial_blocks = block_mgr.get_block_table(msg).copy()
        assert len(initial_blocks) == 4
        assert msg.num_ignored_history == 0

        # history_len=34 keeps [2, 34) in window -> block 0 is still live.
        msg.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.PREFILL)
        block_mgr.allocate(msg, prealloc_size=prealloc_size)
        assert msg.num_ignored_history == 0
        assert np.array_equal(block_mgr.get_block_table(msg), initial_blocks)
        assert block_mgr.get_num_free_gpu_blocks() == 2

        # Advance history_len to 48 -> window [16, 48) drops only block 0.
        msg.update_token_ids(torch.ones((13, ), dtype=torch.int64), mode=UpdateTokenMode.DECODE)
        msg.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.DECODE)
        assert msg.num_history_ids == 48
        block_mgr.allocate(msg, prealloc_size=prealloc_size)
        updated_blocks = block_mgr.get_block_table(msg)
        assert msg.num_ignored_history == block_size
        assert len(updated_blocks) == 4
        assert np.array_equal(updated_blocks[:3], initial_blocks[1:])
        assert updated_blocks[3] == initial_blocks[0]
        assert block_mgr.get_num_free_gpu_blocks() == 2

        # Non-block-aligned window_size=20 with prealloc_size=16:
        # history_len=35 keeps token 15 in block 0; history_len=36 drops block 0.
        scheduler_unaligned = self._build_window_scheduler(
            num_gpu_blocks=6,
            window_size=20,
            block_size=block_size,
        )
        mgr_unaligned = scheduler_unaligned.block_manager
        sess_unaligned = scheduler_unaligned.add_session(0)
        msg_u = sess_unaligned.add_sequence(torch.ones((35, ), dtype=torch.int64))
        mgr_unaligned.allocate(msg_u, prealloc_size=prealloc_size)
        blocks_u = mgr_unaligned.get_block_table(msg_u).copy()
        msg_u.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.PREFILL)
        mgr_unaligned.allocate(msg_u, prealloc_size=prealloc_size)
        assert msg_u.num_ignored_history == 0
        assert np.array_equal(mgr_unaligned.get_block_table(msg_u), blocks_u)

        msg_u.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.DECODE)
        assert msg_u.num_history_ids == 36
        mgr_unaligned.allocate(msg_u, prealloc_size=prealloc_size)
        assert msg_u.num_ignored_history == block_size
        assert len(mgr_unaligned.get_block_table(msg_u)) == 3
        assert np.array_equal(mgr_unaligned.get_block_table(msg_u), blocks_u[1:])
        assert mgr_unaligned.get_num_free_gpu_blocks() == 3

    def test_win_alloc_oom_does_not_mutate_or_leak(self):
        """OOM in WindowBlockManager.allocate must leave state untouched."""
        block_size = 16
        scheduler = self._build_window_scheduler(
            num_gpu_blocks=4,
            window_size=32,
            block_size=block_size,
        )
        block_mgr = scheduler.block_manager
        sess = scheduler.add_session(0)

        msg = sess.add_sequence(torch.ones((48, ), dtype=torch.int64))
        block_mgr.allocate(msg)
        assert block_mgr.get_num_free_gpu_blocks() == 1
        before_blocks = block_mgr.get_block_table(msg).copy()

        # history_len=48 -> D=1, num_all_ids=96 -> R=3, net needed=2 > free(1).
        msg.update_token_ids(torch.ones((48, ), dtype=torch.int64), mode=UpdateTokenMode.PREFILL)
        assert not block_mgr.can_allocate(msg)
        with pytest.raises(MemoryError):
            block_mgr.allocate(msg)

        assert msg.num_ignored_history == 0
        assert np.array_equal(block_mgr.get_block_table(msg), before_blocks)
        assert block_mgr.get_num_free_gpu_blocks() == 1

        block_mgr.free(msg)
        assert block_mgr.get_num_free_gpu_blocks() == 4

    def test_win_schedule_running_and_long_context_reuse_dropped_blocks(self):
        """RecomputeEvictionHelper accounts for recyclable dropped blocks."""
        block_size = 16
        window_size = 32

        # 1. schedule_running keeps a running sequence when free_gpu_blocks == 0
        #    and a dropped window block covers the newly required block.
        scheduler = self._build_window_scheduler(
            num_gpu_blocks=3,
            window_size=window_size,
            block_size=block_size,
        )
        block_mgr = scheduler.block_manager
        sess = scheduler.add_session(0)
        seq = sess.add_sequence(torch.ones((48, ), dtype=torch.int64))
        output = scheduler.schedule(is_prefill=True, prealloc_size=0)
        assert output.running == [seq]
        scheduler.activate_seqs(output.running)
        assert block_mgr.get_num_free_gpu_blocks() == 0

        seq.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.PREFILL)
        valid_mask = scheduler.schedule_running([seq], num_required_tokens=1, prealloc_size=1)
        assert valid_mask == [True]
        assert seq.status == MessageStatus.RUNNING
        assert seq.num_ignored_history == block_size
        assert len(block_mgr.get_block_table(seq)) == 3
        assert block_mgr.get_num_free_gpu_blocks() == 0

        # 2. Stopped sequences are not evicted when dropped blocks cover growth,
        #    but ARE evicted when net extra blocks are genuinely required.
        scheduler_evict = self._build_window_scheduler(
            num_gpu_blocks=4,
            window_size=window_size,
            block_size=block_size,
        )
        mgr_evict = scheduler_evict.block_manager
        sess_keep = scheduler_evict.add_session(0)
        seq_stopped = sess_keep.add_sequence(torch.ones((16, ), dtype=torch.int64))
        out_stopped = scheduler_evict.schedule(is_prefill=True, prealloc_size=0)
        scheduler_evict.activate_seqs(out_stopped.running)
        seq_stopped.finish()
        assert seq_stopped.status == MessageStatus.STOPPED
        assert seq_stopped.num_blocks == 1

        sess_run = scheduler_evict.add_session(1)
        seq_run = sess_run.add_sequence(torch.ones((48, ), dtype=torch.int64))
        out_run = scheduler_evict.schedule(is_prefill=True, prealloc_size=0)
        scheduler_evict.activate_seqs(out_run.running)
        assert mgr_evict.get_num_free_gpu_blocks() == 0

        # prealloc_size=1: R=1, D=1 -> net needed=0 -> seq_stopped stays intact.
        seq_run.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.PREFILL)
        valid_mask = scheduler_evict.schedule_running([seq_run], num_required_tokens=1, prealloc_size=1)
        assert valid_mask == [True]
        assert seq_stopped.num_blocks == 1
        assert seq_run.num_ignored_history == block_size

        # Advance to history_len=64, prealloc_size=16 -> R=2, D=1 -> net needed=1
        # -> seq_stopped is evicted to satisfy the 1 net GPU block needed.
        seq_run.update_token_ids(torch.ones((15, ), dtype=torch.int64), mode=UpdateTokenMode.DECODE)
        seq_run.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.DECODE)
        assert seq_run.num_history_ids == 64
        valid_mask = scheduler_evict.schedule_running([seq_run], num_required_tokens=1, prealloc_size=16)
        assert valid_mask == [True]
        assert seq_stopped.num_blocks == 0
        assert seq_run.num_ignored_history == block_size * 2
        assert len(mgr_evict.get_block_table(seq_run)) == 4
        assert mgr_evict.get_num_free_gpu_blocks() == 0

        # 3. reserve_long_context_chunk succeeds when free_gpu_blocks == 0 and
        #    a dropped window block covers the next chunk.
        scheduler_lc = self._build_window_scheduler(
            num_gpu_blocks=3,
            window_size=window_size,
            block_size=block_size,
            max_prefill_token_num=32,
        )
        mgr_lc = scheduler_lc.block_manager
        sess_lc = scheduler_lc.add_session(0)
        seq_lc = sess_lc.add_sequence(torch.ones((96, ), dtype=torch.int64))
        out_lc = scheduler_lc.schedule(is_prefill=True, prealloc_size=0)
        assert out_lc.running == [seq_lc]
        scheduler_lc.activate_seqs(out_lc.running)
        assert seq_lc.kv_token_limit == 32
        assert mgr_lc.get_num_free_gpu_blocks() == 1

        seq_lc.set_step(32)
        assert scheduler_lc.reserve_long_context_chunk(seq_lc, chunk_size=16)
        assert mgr_lc.get_num_free_gpu_blocks() == 0

        seq_lc.set_step(48)
        assert scheduler_lc.reserve_long_context_chunk(seq_lc, chunk_size=16)
        assert seq_lc.num_ignored_history == block_size
        assert len(mgr_lc.get_block_table(seq_lc)) == 3
        assert mgr_lc.get_num_free_gpu_blocks() == 0
