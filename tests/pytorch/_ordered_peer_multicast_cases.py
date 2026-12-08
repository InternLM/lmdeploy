# Copyright (c) OpenMMLab. All rights reserved.
import os

import torch
import torch.distributed as dist

from lmdeploy.pytorch.backends.cuda.comm.communicator import BatchInvariantCudaCommunicator
from lmdeploy.pytorch.kernels.cuda import ordered_sum


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(7 - rank if os.getenv('REVERSE_DEVICES') == '1' else rank)
    dist.init_process_group('nccl')
    group = dist.new_group(backend='gloo')
    comm = BatchInvariantCudaCommunicator(dist.group.WORLD, cpu_group=group)
    reference = BatchInvariantCudaCommunicator(dist.group.WORLD)
    assert comm._peer_workspace is not None
    original = ordered_sum.rank_ordered_peer_multicast
    calls = []

    def counted(*args):
        calls.append(True)
        return original(*args)

    ordered_sum.rank_ordered_peer_multicast = counted
    try:
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for nbytes in (128, 16 * 1024 * 1024, 32 * 1024 * 1024 - 4,
                           32 * 1024 * 1024, 32 * 1024 * 1024 + 4):
                src = torch.empty(nbytes // dtype.itemsize, dtype=dtype, device='cuda')
                out, expected = torch.empty_like(src), torch.empty_like(src)
                before = len(calls)
                for step in range(3):
                    if step == 0:
                        base = {torch.float32: 2**24, torch.bfloat16: 256, torch.float16: 2048}[dtype]
                        src.fill_([base, 1, -base, 1][rank % 4])
                    else:
                        src.normal_()
                    if step == 2:
                        src[:3] = float('nan')
                        src[3] = float('inf')
                        src[4] = -0.
                    out.copy_(src)
                    expected.copy_(src)
                    reference.all_reduce_(expected)
                    comm.all_reduce_(out)
                    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
                assert (len(calls) > before) == (dtype == torch.float32 and nbytes == 32 * 1024 * 1024)
                if dtype == torch.float32 and nbytes == 32 * 1024 * 1024:
                    src.normal_()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out.copy_(src)
                        comm.all_reduce_(out)
                    for _ in range(4):
                        src.normal_()
                        expected.copy_(src)
                        reference.all_reduce_(expected)
                        graph.replay()
                        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
                    graph.reset()
        torch.cuda.synchronize()
        if rank == 0:
            print('ORDERED_MULTICAST_TESTS_PASSED', flush=True)
    finally:
        ordered_sum.rank_ordered_peer_multicast = original
        comm.close()
        reference.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
