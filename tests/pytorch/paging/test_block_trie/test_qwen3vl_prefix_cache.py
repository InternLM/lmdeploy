"""Qwen3-VL image identities, positions and safe prefix-cache cuts."""
import numpy as np
import pytest
import torch

from lmdeploy.pytorch.long_context import get_long_context_chunk_limit, plan_long_context_chunk
from lmdeploy.pytorch.messages import SequenceMeta
from lmdeploy.pytorch.models.qwen3_vl import Qwen3VLInputProcessor
from lmdeploy.pytorch.multimodal.data_type import ensure_multimodal_content_hashes, make_multimodal_content_hash
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.vl.constants import Modality

TEXT = 1
VISION_START = 151652
VISION_END = 151653
IMAGE_PAD = 151655
GRID_4x8 = (1, 4, 8)  # 2x4 merged tokens
GRID_8x4 = (1, 8, 4)  # 4x2 merged tokens, same token and pixel-row count


@pytest.fixture
def seq_meta(block_size):
    return SequenceMeta(block_size, strategy=ARSequenceStrategy(), use_mrope=True)


def _image(grid, value):
    t, h, w = grid
    return dict(grid=torch.tensor([t, h, w]), pixels=torch.full((t * h * w, 4), value, dtype=torch.float32))


def _build_request(block_size, images, tail=None):
    """Put each image in its own block: text block, then [VS, pads, VE, text...]
    per image followed by a text block, plus one trailing token."""
    token_ids = [TEXT] * block_size
    input_mms = []
    for image in images:
        t, h, w = image['grid'].tolist()
        num_pads = t * h * w // 4
        start = len(token_ids)
        end = start + num_pads + 2
        token_ids += [VISION_START] + [IMAGE_PAD] * num_pads + [VISION_END]
        input_mms.append(
            dict(modality=Modality.IMAGE,
                 image_grid_thw=image['grid'],
                 pixel_values=image['pixels'],
                 offset=(start + 1, end - 1),
                 image_token_id=IMAGE_PAD))
        token_ids += [TEXT] * (block_size - (end - start))
        token_ids += [TEXT] * block_size
    token_ids += [2] if tail is None else tail
    return token_ids, input_mms


def _preprocess(token_ids, input_mms):
    """Mirror Engine._on_add_message for a prefix-cache-enabled engine."""
    processor = Qwen3VLInputProcessor(config=None, dtype=torch.float32)
    result = processor.preprocess_input(token_ids, input_mms)
    return result.input_ids, ensure_multimodal_content_hashes(result.input_multimodals)


def _add(scheduler, token_ids, input_mms):
    token_ids, multimodals = _preprocess(token_ids, input_mms)
    return scheduler.add_session(len(scheduler.sessions)).add_sequence(token_ids, multimodals=multimodals)


def _cache(scheduler, token_ids, input_mms):
    seq = _add(scheduler, token_ids, input_mms)
    scheduler.block_manager.allocate(seq)
    scheduler.block_trie.allocate(seq)
    return seq


def _match(scheduler, token_ids, input_mms):
    seq = _add(scheduler, token_ids, input_mms)
    scheduler.block_trie.match(seq)
    assert seq.num_history_ids == len(seq.logical_blocks) * scheduler.cache_config.block_size
    return seq


def _reference_positions(token_ids, input_mms):
    """Qwen3-VL mrope: text advances by one, an image advances by max(t, h/2, w/2)."""
    pos, out, i = 0, [], 0
    by_start = {mm['offset'][0]: mm for mm in input_mms}
    while i < len(token_ids):
        mm = by_start.get(i)
        if mm is None:
            out.append([pos] * 3)
            pos, i = pos + 1, i + 1
            continue
        t, h, w = mm['image_grid_thw'].tolist()
        h, w = h // 2, w // 2
        for ti in range(t):
            for hi in range(h):
                for wi in range(w):
                    out.append([pos + ti, pos + hi, pos + wi])
        pos += max(t, h, w)
        i = mm['offset'][1]
    return np.array(out, dtype=np.int64)


A = _image(GRID_4x8, 1.0)
B = _image(GRID_4x8, 2.0)
A_TRANSPOSED = _image(GRID_8x4, 1.0)


class TestQwen3VLPrefixCache:

    def test_processor_spans_hash_content_layout_and_positions(self, scheduler, block_size):
        token_ids, input_mms = _build_request(block_size, [A, A_TRANSPOSED])
        seq = _add(scheduler, token_ids, input_mms)

        datas = seq.history_multimodals.multimodals['mm_data']
        spans = seq.prefix_cache.multimodal_spans
        assert [(s.start, s.end) for s in spans] == [mm['offset'] for mm in input_mms]
        for span, data in zip(spans, datas):
            assert span.modality == Modality.IMAGE.value
            assert span.content_hash == make_multimodal_content_hash(data.data, data.meta, data.mrope_pos_ids)
        # Same pixels and token count but a transposed grid must not share identity.
        assert spans[0].content_hash != spans[1].content_hash
        np.testing.assert_array_equal(seq.history_mrope_pos_ids[0:len(token_ids)],
                                      _reference_positions(token_ids, input_mms))

    @pytest.mark.parametrize('cached,query,hit_blocks', [
        pytest.param([A, B], [A, B], 5, id='same-images'),
        pytest.param([A, B], [A, A], 3, id='different-second-image'),
        pytest.param([A, B], [B, B], 1, id='different-first-image'),
        pytest.param([A, B], [B, A], 1, id='swapped-order'),
        pytest.param([A, A], [A, A], 5, id='repeated-image'),
        pytest.param([A, A], [A, B], 3, id='repeated-then-different'),
        pytest.param([A, B], [A_TRANSPOSED, B], 1, id='same-pixels-transposed-grid'),
    ])
    def test_same_tokens_reuse_only_matching_images(self, scheduler, block_size, cached, query, hit_blocks):
        cached_ids, cached_mms = _build_request(block_size, cached)
        query_ids, query_mms = _build_request(block_size, query)
        assert query_ids == cached_ids
        cached_seq = _cache(scheduler, cached_ids, cached_mms)

        seq = _match(scheduler, query_ids, query_mms)

        hit = hit_blocks * block_size
        assert seq.num_history_ids == hit
        np.testing.assert_array_equal(seq.logical_blocks.get_real_blocks(),
                                      cached_seq.logical_blocks.get_real_blocks()[:hit_blocks])
        # The uncached suffix is forwarded with the query's own native positions.
        np.testing.assert_array_equal(seq.mrope_pos_ids, _reference_positions(query_ids, query_mms)[hit:])

    @pytest.mark.parametrize('budget', [3, 9, 20])
    @pytest.mark.parametrize('warm', [False, True])
    def test_chunked_prefill_keeps_whole_uncached_images_and_positions(self, scheduler, block_size, budget, warm):
        if warm:
            _cache(scheduler, *_build_request(block_size, [A, B]))
        ids, images = _build_request(block_size, [A, A_TRANSPOSED])
        seq = _match(scheduler, ids, images)
        start = seq.num_history_ids
        assert start == (3 * block_size if warm else 0)
        positions = _reference_positions(ids, images)
        seen = []
        while seq.num_token_ids:
            plan = plan_long_context_chunk(seq, get_long_context_chunk_limit(seq, budget))
            assert plan.chunk_size > 0
            np.testing.assert_array_equal(seq.mrope_pos_ids[:plan.chunk_size],
                                          positions[plan.chunk_start:plan.chunk_end])
            spans = (plan.multimodals or {}).get('mm_data', [])
            assert ids[plan.chunk_start:plan.chunk_end].count(IMAGE_PAD) == sum(mm.end - mm.start for mm in spans)
            for mm in spans:
                assert plan.chunk_start <= mm.start < mm.end <= plan.chunk_end
                seen.append((mm.start, mm.end))
            seq.set_step(plan.chunk_end)
        assert seen == [mm['offset'] for mm in images if mm['offset'][0] >= start]

    def test_divergence_inside_image_block_rewinds_to_safe_cut(self, scheduler, block_size):
        # Image 8 tokens + VS/VE starting mid block 0 and ending in block 1.
        token_ids = [TEXT] * (block_size // 2)
        start = len(token_ids)
        token_ids += [VISION_START] + [IMAGE_PAD] * 8 + [VISION_END]
        end = len(token_ids)
        token_ids += [TEXT] * (3 * block_size - end) + [2]
        input_mms = [
            dict(modality=Modality.IMAGE,
                 image_grid_thw=A['grid'],
                 pixel_values=A['pixels'],
                 offset=(start + 1, end - 1),
                 image_token_id=IMAGE_PAD)
        ]
        _cache(scheduler, token_ids, input_mms)

        exact = _match(scheduler, token_ids, input_mms)
        assert exact.num_history_ids == 3 * block_size

        # Diverge in block 1 after the image: the trie would keep block 0, but
        # that cut is inside the image span, so reuse rewinds to the page
        # boundary before the image.
        diverged = list(token_ids)
        diverged[2 * block_size - 1] = 3
        seq = _match(scheduler, diverged, input_mms)
        assert not seq.is_prefix_cache_boundary_safe(block_size)
        assert seq.is_prefix_cache_boundary_safe(start + 1)
        assert seq.num_history_ids == 0
        np.testing.assert_array_equal(seq.mrope_pos_ids, _reference_positions(diverged, input_mms))
