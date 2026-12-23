import pytest
import torch


class TestBitonicTopk:

    @pytest.fixture
    def device(self):
        yield 'cuda'

    @pytest.fixture
    def k(self):
        yield 2048

    @pytest.fixture
    def q_seqlens(self, device):
        ret = [4, 16, 1, 32]
        ret = torch.tensor(ret, dtype=torch.int32, device=device)
        yield ret

    @pytest.fixture
    def kv_seqlens(self, device):
        ret = [1024, 2048, 4096, 4096 + 133]
        ret = torch.tensor(ret, dtype=torch.int32, device=device)
        yield ret

    @pytest.fixture
    def batch_size(self, kv_seqlens):
        return kv_seqlens.numel()

    @pytest.fixture
    def max_kv_len(self, kv_seqlens):
        return kv_seqlens.max().item()

    @pytest.fixture
    def scores(self, q_seqlens, max_kv_len, device):
        num_tokens = q_seqlens.sum().item()
        yield torch.randn((num_tokens, max_kv_len), device=device)

    @pytest.fixture
    def gt(self, scores, q_seqlens, kv_seqlens, k):
        batch_size = kv_seqlens.numel()
        num_tokens, _ = scores.shape
        topk_indices = torch.empty((num_tokens, k), dtype=torch.int32, device=scores.device)
        topk_indices.fill_(-1)

        start = 0
        for i in range(batch_size):
            q_seqlen = q_seqlens[i].item()
            seqlen = kv_seqlens[i].item()
            tmp_k = min(seqlen, k)
            end = start + q_seqlen
            _, topk_indices[start:end, :seqlen] = torch.topk(scores[start:end, :seqlen],
                                                             tmp_k,
                                                             largest=True,
                                                             sorted=True)
            start = end
        return topk_indices

    def test_bitonic_topk(self, scores, q_seqlens, kv_seqlens, k, gt):
        from lmdeploy.pytorch.kernels.cuda.bitonic_topk import bitonic_topk
        out = bitonic_topk(scores, q_seqlens=q_seqlens, kv_seqlens=kv_seqlens, k=k, fill=-1, sorted=True)
        gt[gt < 0] = 0
        out[out < 0] = 0
        gt_score = torch.gather(scores, 1, gt.to(torch.int64))
        out_score = torch.gather(scores, 1, out.to(torch.int64))
        torch.testing.assert_close(gt_score, out_score)

    @pytest.mark.parametrize('values', [
        [2., 2., 2., 2.],
        [-3., -2., -1., 0., -3., -2., -1., 0.],
        [1., 5., 3., float('nan'), 4., 2., 0., -3.],
        [1., float('nan'), 3., 2., float('nan'), float('inf'), -1., 0.],
    ])
    def test_distinct_indices(self, device, values):
        from lmdeploy.pytorch.kernels.cuda.bitonic_topk import bitonic_topk

        scores = torch.tensor([values], device=device)
        q_seqlens = torch.tensor([1], dtype=torch.int32, device=device)
        kv_seqlens = torch.tensor([len(values)], dtype=torch.int32, device=device)
        k = 4
        ids = bitonic_topk(scores, q_seqlens, kv_seqlens, k)

        # Ties allow different orders, but each position must be selected at most once.
        assert ids.unique().numel() == k
        selected = scores.gather(1, ids.long())
        torch.testing.assert_close(selected, scores.topk(k).values, equal_nan=True)

    @pytest.mark.parametrize('values, descending, threshold, expected', [
        # A real score can equal the old hard-coded padding value.
        ([3., -1500001., 5., 2., -1e6, -1500005., -1500006.], True, -2e6, [2, 0, 3, 4]),
        # The same score is masked at the default threshold.
        ([3., -1500001., 5., 2., -1e6, -1500005., -1500006.], True, -1e6, [2, 0, 3, -7]),
        # Even +inf and NaN must come before padding in a short ascending row.
        ([float('nan'), 1., float('inf')], False, -1e6, [1, 2, 0, -7]),
        ([torch.iinfo(torch.int64).max, -1, 3], False, -1e6, [1, 2, 0, -7]),
    ])
    def test_partial_block_padding(self, device, values, descending, threshold, expected):
        from lmdeploy.pytorch.kernels.cuda.bitonic_topk import bitonic_topk

        scores = torch.tensor([values], device=device)
        q_seqlens = torch.tensor([1], dtype=torch.int32, device=device)
        kv_seqlens = torch.tensor([len(values)], dtype=torch.int32, device=device)
        ids = bitonic_topk(scores, q_seqlens, kv_seqlens, 4, fill=-7, descending=descending, threshold=threshold)
        torch.testing.assert_close(ids, torch.tensor([expected], dtype=torch.int32, device=device))

    def test_unsorted_multiple_blocks(self, device):
        from lmdeploy.pytorch.kernels.cuda.bitonic_topk import bitonic_topk

        # Even without ordered output, merging two blocks requires sorted inputs.
        scores = torch.tensor([[8., 0., 1., 2., 3., 4., 7., 7.]], device=device)
        q_seqlens = torch.tensor([1], dtype=torch.int32, device=device)
        kv_seqlens = torch.tensor([8], dtype=torch.int32, device=device)
        ids = bitonic_topk(scores, q_seqlens, kv_seqlens, 4, sorted=False)
        assert set(ids[0].tolist()) == {0, 5, 6, 7}
