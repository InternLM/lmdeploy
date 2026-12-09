# Copyright (c) OpenMMLab. All rights reserved.
"""Large-tensor bounded reads used by the Engram table loader."""

import pytest
import torch
from safetensors.torch import save_file

from lmdeploy.pytorch.weight_loader.safetensors_rows import iter_tensor_rows, read_header, read_tensor


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float8_e4m3fn])
def test_reads_only_requested_rows_in_bounded_chunks(tmp_path, dtype):
    path = tmp_path / 'model.safetensors'
    weight = torch.arange(24).reshape(6, 4).float().to(dtype)
    save_file({'embed.weight': weight}, str(path))
    metadata, _ = read_header(str(path))
    assert metadata['embed.weight']['shape'] == [6, 4]
    chunks = list(iter_tensor_rows(str(path), 'embed.weight', 1, 5,
                                   max_chunk_bytes=2 * 4 * weight.element_size()))
    assert [row for row, _ in chunks] == [1, 3]
    torch.testing.assert_close(torch.cat([part for _, part in chunks]).float(), weight[1:5].float())


def test_rejects_out_of_range_rows(tmp_path):
    path = tmp_path / 'model.safetensors'
    save_file({'embed.weight': torch.zeros(2, 4)}, str(path))
    with pytest.raises(ValueError, match='range'):
        list(iter_tensor_rows(str(path), 'embed.weight', 0, 3))


def test_bounded_whole_tensor_read(tmp_path):
    path = tmp_path / 'model.safetensors'
    weight = torch.arange(12).reshape(3, 4).bfloat16()
    save_file({'small.weight': weight}, str(path))
    torch.testing.assert_close(read_tensor(str(path), 'small.weight'), weight)
    with pytest.raises(ValueError, match='bounded read limit'):
        read_tensor(str(path), 'small.weight', max_tensor_bytes=weight.numel() - 1)
