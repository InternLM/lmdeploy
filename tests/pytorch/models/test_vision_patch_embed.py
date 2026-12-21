# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5VisionPatchEmbed
from lmdeploy.pytorch.models.qwen3_vl import Qwen3VLVisionPatchEmbed


@pytest.mark.parametrize('embed_cls', [Qwen3_5VisionPatchEmbed, Qwen3VLVisionPatchEmbed], ids=['qwen3.5', 'qwen3-vl'])
@pytest.mark.parametrize('device,dtype', [
    ('cpu', torch.float32),
    ('cuda', torch.float32),
    ('cuda', torch.float16),
    ('cuda', torch.bfloat16),
])
def test_vision_patch_embed(embed_cls, device, dtype):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('requires CUDA BF16')

    generator = torch.Generator(device=device).manual_seed(0)
    config = SimpleNamespace(patch_size=4, temporal_patch_size=2, in_channels=3, hidden_size=16)
    proj = torch.nn.Conv3d(3, 16, (2, 4, 4), stride=(2, 4, 4), dtype=dtype, device=device)
    with torch.no_grad():
        proj.weight.uniform_(-0.1, 0.1, generator=generator)
        proj.bias.uniform_(-0.1, 0.1, generator=generator)
    embed = embed_cls(config, dtype=dtype, device=device)
    # Load the original 5D checkpoint weight and 1D bias without key remapping.
    embed.load_state_dict({f'proj.{name}': param for name, param in proj.state_dict().items()}, strict=True)
    patches = torch.randn(43, 3 * 2 * 4 * 4, device=device, generator=generator)

    with torch.inference_mode():
        if device == 'cuda':
            # A numerical match alone wouldn't catch a fallback to Conv3d.
            with patch.object(embed.proj, 'forward', side_effect=AssertionError('unexpected CUDA Conv3d')):
                result = embed(patches)
            # Use an independent FP64 Conv3d oracle. Native CUDA Conv3d can
            # use TF32 for FP32 inputs or round before adding the bias.
            quantized = patches.to(dtype).cpu().double().view(-1, 3, 2, 4, 4)
            reference = proj.cpu().double()(quantized).view(-1, 16).to(dtype)
            result = result.cpu()
            assert result.shape == reference.shape
            assert result.dtype == dtype
            if dtype == torch.float32:
                torch.testing.assert_close(result, reference, rtol=1e-6, atol=2e-6)
            else:
                ulp = (reference.nextafter(torch.full_like(reference, float('inf'))) - reference).float()
                assert torch.all((result.float() - reference.float()).abs() <= ulp + 2e-6)
        else:
            reference = proj(patches.view(-1, 3, 2, 4, 4)).view(-1, 16)
            with patch.object(embed.proj, 'forward', wraps=embed.proj.forward) as conv:
                result = embed(patches)
            conv.assert_called_once()
            torch.testing.assert_close(result, reference, atol=0, rtol=0)
