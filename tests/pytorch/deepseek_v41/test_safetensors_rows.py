# Copyright (c) OpenMMLab. All rights reserved.
"""Large-tensor bounded reads used by the Engram table loader."""

import pytest
import torch
from safetensors.torch import save_file

from lmdeploy.pytorch.weight_loader.safetensors_rows import iter_tensor_rows, read_header, read_tensor


def test_import_without_e8m0_keeps_ordinary_weight_loading(tmp_path, monkeypatch):
    import json
    import runpy
    import struct

    from lmdeploy.pytorch.weight_loader import safetensors_rows

    path = tmp_path / 'ordinary.safetensors'
    weight = torch.arange(12).reshape(3, 4).float()
    save_file({'weight': weight}, str(path))
    monkeypatch.delattr(torch, 'float8_e8m0fnu', raising=False)
    module = runpy.run_path(safetensors_rows.__file__)
    torch.testing.assert_close(module['read_tensor'](str(path), 'weight'), weight)
    rows = list(module['iter_tensor_rows'](str(path), 'weight', 1, 3))
    torch.testing.assert_close(rows[0][1], weight[1:])
    header = json.dumps({'scale': {'dtype': 'F8_E8M0', 'shape': [1, 1], 'data_offsets': [0, 1]}}).encode()
    path.write_bytes(struct.pack('<Q', len(header)) + header + b'\x7f')
    with pytest.raises(ValueError, match='dtype'):
        module['read_tensor'](str(path), 'scale')
    with pytest.raises(ValueError, match='dtype'):
        list(module['iter_tensor_rows'](str(path), 'scale', 0, 1))


def test_common_weight_loader_import_without_e8m0():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, '-c',
                             "import torch; torch.__dict__.pop('float8_e8m0fnu', None); "
                             'import lmdeploy.pytorch.weight_loader.model_weight_loader'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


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
