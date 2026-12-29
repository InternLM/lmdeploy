# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin Qwen4 sparse attention model re-exports delegating to ``lmdeploy.pytorch.nn.qsa``."""

from lmdeploy.pytorch.backends.qsa import (
    DefaultQSAAttentionMetaBuilder,
    Qwen4AttentionMetadata,
    Qwen4DecodeGraphGeometry,
    _score_workspace_bytes,
    _workspace_row_bytes,
    qsa_decode_graph_geometry,
    qsa_decode_graph_width,
    qsa_decode_kv_buckets,
    qsa_graph_tile_size,
    qsa_graph_warmup_lengths,
    qsa_long_decode_upper,
)
from lmdeploy.pytorch.nn.qsa import QSAAttention as Qwen4Attention
from lmdeploy.pytorch.nn.qsa import QSAIndexer as Qwen4Indexer

__all__ = [
    'DefaultQSAAttentionMetaBuilder',
    'Qwen4Attention',
    'Qwen4AttentionMetadata',
    'Qwen4DecodeGraphGeometry',
    'Qwen4Indexer',
    '_score_workspace_bytes',
    '_workspace_row_bytes',
    'qsa_decode_graph_geometry',
    'qsa_decode_graph_width',
    'qsa_decode_kv_buckets',
    'qsa_graph_tile_size',
    'qsa_graph_warmup_lengths',
    'qsa_long_decode_upper',
]
