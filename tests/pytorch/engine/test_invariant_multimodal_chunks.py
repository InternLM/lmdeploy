"""Prompt chunks must preserve the64-token FLA arithmetic grid and media
spans."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.long_context import get_long_context_chunk_limit, plan_long_context_chunk
from lmdeploy.pytorch.messages import SequenceMeta


@dataclass
class Span:
    start: int
    end: int


class Seq:
    def __init__(self, end, spans=(), *, history=0, shift=0, bi=True, save=0):
        self.num_history_ids = history
        self.input_end_pos = end
        self.prefill_input_shift = shift
        self.spans = [Span(*v) for v in spans]
        self.history_embeddings = []
        self._seq_meta = SequenceMeta(
            64,
            enable_batch_invariant=bi,
            enable_prefix_caching=bool(save),
            prefill_save_alignment=save,
            compact_prefill_checkpoint_stride=64 if save else 0,
        )
        self.prefix_cache = SimpleNamespace(multimodal_spans=self.spans)

    @property
    def num_token_ids(self):
        return self.input_end_pos - self.num_history_ids

    def get_input_multimodals(self):
        return {'image': [s for s in self.spans if s.end > self.num_history_ids]}

    def get_chunk_limit_multimodals(self):
        return {'image': self.spans}

    def is_prefix_cache_boundary_safe(self, step):
        return not any(max(0, s.start - self.prefill_input_shift) < step < s.end for s in self.spans)


def walk(seq, budget):
    plans = []
    seen = []
    while seq.num_token_ids:
        assert len(plans) < 100
        plan = plan_long_context_chunk(seq, get_long_context_chunk_limit(seq, budget))
        assert plan.chunk_size > 0, 'Planner must make progress'
        if seq._seq_meta.enable_batch_invariant and not plan.is_last_chunk:
            assert plan.chunk_size % 64 == 0
        for data in (plan.multimodals or {}).values():
            for s in data:
                assert s.end <= plan.chunk_end and s.start >= seq.num_history_ids
                seen.append((s.start, s.end))
        plans.append(plan)
        seq.num_history_ids = plan.chunk_end
    assert sorted(seen) == sorted((s.start, s.end) for s in seq.spans if s.end > plans[0].chunk_start)
    return plans


@pytest.mark.parametrize('shift', [0, 1])
@pytest.mark.parametrize('save', [0, 1024])
def test_real_crossing_image_cut_is_1920_for_both_ar_and_mtp(shift, save):
    plans = walk(Seq(2081, [(1982, 2078)], shift=shift, save=save), 2048)
    assert [p.chunk_size for p in plans] == [1920, 161]


@pytest.mark.parametrize('shift,expected', [(0, [1982, 99]), (1, [1981, 100])])
def test_off_retains_original_media_shift_cut(shift, expected):
    assert [p.chunk_size for p in walk(Seq(2081, [(1982, 2078)], shift=shift, bi=False), 2048)] == expected


@pytest.mark.parametrize('history', [0, 17, 1024])
def test_alignment_is_relative_to_the_existing_state_history(history):
    plans = walk(Seq(history + 4001, history=history), 1000)
    assert [p.chunk_size for p in plans] == [960, 960, 960, 960, 161]


@pytest.mark.parametrize('shift', [0, 1])
def test_padding_can_rewind_across_previous_media_without_splitting_it(shift):
    plans = walk(Seq(2081, [(1900, 1970), (1982, 2078)], shift=shift), 2048)
    assert [p.chunk_size for p in plans] == [1856, 225]


@pytest.mark.parametrize('shift', [0, 1])
def test_padded_media_groups_have_enough_capacity_to_avoid_zero_progress(shift):
    plans = walk(Seq(280, [(10, 140), (150, 220)], shift=shift), 31)
    assert [p.chunk_size for p in plans] == [256, 24]


@pytest.mark.parametrize('shift', [0, 1])
def test_large_media_includes_alignment_padding(shift):
    plans = walk(Seq(1100, [(1, 1025)], shift=shift), 1024)
    assert [p.chunk_size for p in plans] == [1088, 12]


@pytest.mark.parametrize('save,end,expected', [(96, 160, [64, 64, 32]), (16, 100, [64, 36])])
def test_optional_checkpoint_cannot_force_a_noncanonical_cut(save, end, expected):
    plans = walk(Seq(end, save=save), 32)
    assert [p.chunk_size for p in plans] == expected
    assert all(not p.checkpoint_step or (p.checkpoint_step - p.chunk_start) % 64 == 0 for p in plans)


def test_small_final_prompt_does_not_require_fake_padding_tokens():
    plans = walk(Seq(17), 1)
    assert len(plans) == 1 and plans[0].chunk_size == 17


@pytest.mark.parametrize('first,middle,expected', [
    (32, 21, [71]), (32, 620, [480, 670]), (64, 620, [512, 702]),
    (300, 300, [492, 618]), (32, 1024, [480, 992, 1074]),
])
def test_cold_outer_chunks_follow_original_turn_grid(first, middle, expected):
    end_of_middle = first + 1 + middle
    seq = Seq(end_of_middle + 1 + 16)
    seq.past_prefill_ends = (first, end_of_middle)
    ends = []
    while seq.num_token_ids:
        p = plan_long_context_chunk(seq, get_long_context_chunk_limit(seq, 512))
        assert p.chunk_end > seq.num_history_ids
        ends.append(p.chunk_end)
        seq.num_history_ids = p.chunk_end
    assert ends == expected


def test_outer_grid_uses_recurrent_end_and_does_not_split_shifted_media():
    seq = Seq(800, [(470, 509)], shift=1, save=512)
    seq.past_recurrent_spans = ((24, 32),)
    seq.past_prefill_ends = ()
    plan = plan_long_context_chunk(seq, get_long_context_chunk_limit(seq, 512))
    assert plan.chunk_end == 416 and not plan.multimodals  # 32 + 6*64, before shifted media
    assert not plan.checkpoint_step
    seq.num_history_ids = 416
    plan = plan_long_context_chunk(seq, get_long_context_chunk_limit(seq, 512))
    assert plan.is_last_chunk and len(plan.multimodals['image']) == 1
    assert not plan.checkpoint_step  # 512 is not on the grid of the original prompt


def test_short_media_between_turn_resets_does_not_reduce_minimum_progress():
    seq = Seq(250, [(1, 12)])
    seq.past_prefill_ends = (16, 32)
    assert get_long_context_chunk_limit(seq, 8) >= 64
    while seq.num_token_ids:
        p = plan_long_context_chunk(seq, get_long_context_chunk_limit(seq, 8))
        assert p.chunk_end > seq.num_history_ids
        seq.num_history_ids = p.chunk_end


def test_bi_off_does_not_use_prompt_reset_grid():
    seq = Seq(670, bi=False)
    seq.past_prefill_ends = (32, 653)
    seq.past_recurrent_spans = ((70, 98),)
    assert plan_long_context_chunk(seq, 512).chunk_end == 512
