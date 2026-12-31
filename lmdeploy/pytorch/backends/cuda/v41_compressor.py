# Copyright (c) OpenMMLab. All rights reserved.
from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
from lmdeploy.pytorch.kernels.cuda.v41_compressor import _v41_c2_internal_save, c2_compress_and_update_state

from ..compressor import V41CompressorImpl
from .v4_compressor import _get_v4_packed_index_cache_views


class CudaV41CompressorImpl(V41CompressorImpl):
    """CUDA backend implementation of V4.1 ratio-2 KV compression ops."""
    compress_r2 = staticmethod(c2_compress_and_update_state)
    save_c2_internal_state = staticmethod(_v41_c2_internal_save)
    fill_compressed_kv = staticmethod(fill_compressed_kv)
    get_packed_index_cache_views = staticmethod(_get_v4_packed_index_cache_views)
