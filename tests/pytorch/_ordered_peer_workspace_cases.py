# Copyright (c) OpenMMLab. All rights reserved.
import json
import os
from pathlib import Path

# Match Ray's per-worker visibility before importing CUDA-aware modules.
if os.getenv('ISOLATE_VISIBLE_DEVICE'):
    local_rank = int(os.environ['LOCAL_RANK'])
    physical = 3 - local_rank if os.getenv('REVERSE_DEVICES') else local_rank
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES'].split(',')[physical]

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from lmdeploy.pytorch.backends.cuda.comm.communicator import BatchInvariantCudaCommunicator  # noqa: E402


def equal(x, y):
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), (x - y).abs().max().item()


def main():
    rank = int(os.environ['LOCAL_RANK'])
    device = 3 - rank if os.getenv('REVERSE_DEVICES') else rank
    if os.getenv('ISOLATE_VISIBLE_DEVICE'):
        device = 0
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    group = dist.new_group(backend='gloo')
    cand = BatchInvariantCudaCommunicator(dist.group.WORLD, cpu_group=group)
    if os.getenv('ISOLATE_VISIBLE_DEVICE'):
        assert cand._peer_workspace is None
        x = torch.full((4096,), float(rank + 1), device='cuda')
        cand.all_reduce_(x)
        equal(x, torch.full_like(x, 10))
        torch.cuda.synchronize()
        dist.destroy_process_group()
        if rank == 0:
            print('ORDERED_PEER_TESTS_PASSED isolated-visibility NCCL fallback', flush=True)
        return
    assert cand._peer_workspace is not None
    from lmdeploy.pytorch.backends.cuda.batch_invariant import apply_batch_invariant_policy
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    from lmdeploy.pytorch.config import BackendConfig
    apply_batch_invariant_policy(BackendConfig(enable_batch_invariant=True), validate_device=True)
    ordinals = [None] * 4
    dist.all_gather_object(ordinals, torch.cuda.current_device(), group=group)
    reference_rank = ordinals.index(0)
    torch.manual_seed(123)
    all_x = torch.randn(1, 2048, 16384).cuda()
    torch.manual_seed(124)
    all_mixes = torch.randn(1, 2048, 24).cuda()
    prefix = None
    for rows in [384, 2048]:
        x = all_x[:, :rows].contiguous()
        mixes = all_mixes[:, :rows].contiguous()
        actual = TritonHCPrePostImpl(4, 20, 1e-6).try_scale_mixes(mixes, x, 1e-6)
        assert actual is not None
        # An autotuned Torch FP32 reduction is not the fixed BI arithmetic oracle.
        # Exact device/batch invariance and FP32 numerical accuracy are separate properties.
        expected = actual.clone()
        dist.broadcast(expected, src=reference_rank)
        equal(actual, expected)
        if prefix is None:
            prefix = actual.clone()
        else:
            equal(actual[:, :384], prefix)
        accurate = (mixes.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-6)).float()
        torch.testing.assert_close(actual, accurate, rtol=1e-6, atol=1e-7)
    old = BatchInvariantCudaCommunicator(dist.group.WORLD)
    result = []
    for dtype in [torch.bfloat16, torch.float16, torch.float32]:
        for n in [1, 33, 4096, 24576, 384 * 4096, 2048 * 4096]:
            x = torch.empty(n, device='cuda', dtype=dtype)
            src = torch.empty_like(x)

            def fill(step):
                # dtype-specific cancellation catches FP32 accumulator/final-only casting.
                base = {torch.bfloat16: 256, torch.float16: 2048, torch.float32: 2**24}[dtype]
                if step % 2 == 0:
                    src.fill_([base, 1, -base, 1][rank])
                    return torch.full_like(src, 1)
                torch.manual_seed(6000 + step)
                values = torch.randn(4, n, device='cuda', dtype=dtype)
                src.copy_(values[rank])
                expected = values[0].clone()
                for value in values[1:]:
                    expected.add_(value)
                return expected

            expected = fill(0)
            x.copy_(src)
            cand.all_reduce_(x)
            equal(x, expected)
            x.copy_(src)
            old.all_reduce_(x)
            equal(x, expected)
            for fn in [cand.all_reduce_, old.all_reduce_]:
                x.copy_(src)
                fn(x)
                torch.cuda.synchronize()
                dist.barrier(group)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    x.copy_(src)
                    fn(x)
                for step in range(6):
                    expected = fill(step)
                    graph.replay()
                    equal(x, expected)
                graph.reset()
                dist.barrier(group)
            row = dict(dtype=str(dtype), n=n, exact=True, graph_replays=12)
            result.append(row)
            if rank == 0:
                print(row, flush=True)
    # Fallbacks must retain original strided and oversized behavior.
    for x in [
        torch.full((64, 64), float(rank + 1), device='cuda').T,
        torch.full((8388609,), float(rank + 1), device='cuda'),
    ]:
        assert not cand._peer_workspace.all_reduce_(x)
        cand.all_reduce_(x)
        equal(x, torch.full_like(x, 10))
    # Two captured shapes share the workspace only through serialized replay.
    graphs = []
    for n in [4096, 24576, 524289, 8388607]:
        src = torch.full((n,), float(rank + 1), device='cuda', dtype=torch.bfloat16)
        x = src.clone()
        cand.all_reduce_(x)
        torch.cuda.synchronize()
        dist.barrier(group)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            x.copy_(src)
            cand.all_reduce_(x)
        graphs.append((g, src, x))
    for step in range(12):
        for g, src, x in reversed(graphs):
            src.fill_(rank + 1 + step)
            g.replay()
            equal(x, torch.full_like(x, 10 + 4 * step))
    for g, _, _ in graphs:
        g.reset()
    # Moving a serialized producer/consumer pair to a side stream is supported;
    # overlapping collective calls across streams are outside this engine contract.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.full((4096,), float(rank + 1), device='cuda')
        cand.all_reduce_(x)
    torch.cuda.current_stream().wait_stream(stream)
    equal(x, torch.full_like(x, 10))
    torch.cuda.synchronize()
    cand.close()
    assert cand._peer_workspace is None
    dist.barrier(group)
    if rank == 0:
        print(
            'ORDERED_PEER_TESTS_PASSED', len(result), 'cases plus fallback/graph-bucket/stream/close checks', flush=True
        )
    if os.getenv('ORDERED_PEER_REPORT_DIR'):
        out = (
            Path(os.environ['ORDERED_PEER_REPORT_DIR'])
            / f"symm-production-{os.getenv('REVERSE_DEVICES', '0')}-rank{rank}.json"
        )
        out.write_text(json.dumps(result, indent=2))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
