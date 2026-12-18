# Copyright (c) OpenMMLab. All rights reserved.

import argparse
from importlib import import_module
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--turbomind', choices=('enabled', 'disabled'), required=True)
    parser.add_argument('--megamoe', action='store_true')
    args = parser.parse_args()

    import torch

    assert torch.version.cuda == '13.0', torch.version.cuda
    assert 'H200' in torch.cuda.get_device_name(), torch.cuda.get_device_name()
    assert torch.ones(2, device='cuda').sum().item() == 2
    from flashinfer.mla import BatchMLAPagedAttentionWrapper
    from runai_model_streamer import SafetensorsStreamer
    from runai_model_streamer_s3.credentials.credentials import S3Credentials

    from lmdeploy import turbomind

    for module in ('deep_ep', 'deep_gemm', 'flash_kda', 'lmdeploy_flashkda._flashkda_C'):
        import_module(module)
    assert callable(BatchMLAPagedAttentionWrapper)
    assert callable(SafetensorsStreamer) and callable(S3Credentials)
    assert torch.ops._flashkda_C.get_workspace_size.default(1, 1, 1) > 0
    if args.megamoe:
        import_module('deep_gemm_mega')
    expected_turbomind = args.turbomind == 'enabled'
    assert turbomind.is_available() == expected_turbomind, turbomind._import_error
    if expected_turbomind:
        turbomind_dir = Path(turbomind.__file__).resolve().parent
        assert (turbomind_dir / 'include' / 'deep_ep' / 'common' / 'compiled.cuh').is_file()
        assert (turbomind_dir / 'lib' / 'libturbomind_nccl_stub.so').is_file()
    print(f'CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}, LMDeploy {version("lmdeploy")}')
    print(f'FlashInfer {version("flashinfer-python")}, Run:ai Streamer {version("runai-model-streamer")}')
    print(f'TurboMind {args.turbomind}')


if __name__ == '__main__':
    main()
