# Copyright (c) OpenMMLab. All rights reserved.
# dllm
DLLM_MASKED = 0
DLLM_UNMASKED = 1
DLLM_CACHED = 2

# DeepSeek-V4 FlashMLA sparse FP8 layout constants
V4_FLASHMLA_HEAD_DIM = 512
V4_FLASHMLA_D_NOPE = 448
V4_FLASHMLA_D_ROPE = 64
V4_FLASHMLA_TILE_SIZE = 64
V4_FLASHMLA_NUM_TILES = 7
# Each state-slot base must keep FlashMLA's split FP8 value/scale regions
# naturally aligned. The minimum even extent satisfies that layout while
# avoiding storage padding that would be mistaken for a wider logical window.
V4_FLASHMLA_RING_STORAGE_ALIGNMENT = 2
V4_INDEX_SCALE_BYTES = 4
V4_PACKED_TOKEN_DIM = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE + V4_FLASHMLA_NUM_TILES + 1
V4_COMPRESSED_KV_R4_CACHE_NAME = 'v4_compressed_kv_r4_fp8'
V4_COMPRESSED_KV_R128_CACHE_NAME = 'v4_compressed_kv_r128_fp8'
V4_INDEX_KV_R4_CACHE_NAME = 'v4_index_kv_r4'
V4_INDEX_KV_R4_SCALE_CACHE_NAME = 'v4_index_kv_r4_scale'
DSA_INDEXER_K_CACHE_NAME = 'dsa_indexer_k'
DSA_INDEX_SCALE_BYTES = 4

# GLM-5.3 hybrid sequence-state resources.  These names are shared by its
# config declaration and model consumer so they cannot silently drift back to
# anonymous positional state caches.
GLM5_KDA_CONV_STATE = 'glm5_kda_conv'
GLM5_KDA_RECURRENT_STATE = 'glm5_kda_recurrent'
GLM5_KPOOL_TAIL_K_STATE = 'glm5_kpool_tail_k'
GLM5_KPOOL_TAIL_SCORE_STATE = 'glm5_kpool_tail_score'
# Shared GDN/KDA delta-rule ReplaySSM sequence-state cache names.  These names are part
# of the model/cache-engine contract; keep them stable across implementations.
GDN_CONV_STATE_CACHE_NAME = 'gdn_conv_state'
GDN_REPLAY_CHECKPOINT_CACHE_NAME = 'gdn_replay_checkpoint'
GDN_REPLAY_D_CACHE_NAME = 'gdn_replay_d'
GDN_REPLAY_K_CACHE_NAME = 'gdn_replay_k'
GDN_REPLAY_G_CACHE_NAME = 'gdn_replay_g'
GDN_REPLAY_RAW_V_CACHE_NAME = 'gdn_replay_raw_v'
GDN_REPLAY_RAW_K_CACHE_NAME = 'gdn_replay_raw_k'
GDN_REPLAY_BETA_CACHE_NAME = 'gdn_replay_beta'
GDN_REPLAY_CURSOR_CACHE_NAME = 'gdn_replay_cursor'


def v4_packed_index_cache_shape(entries_per_block: int, head_dim: int) -> tuple[int, int, int]:
    """Return the logical uint8 shape for the packed V4 index cache."""
    return (entries_per_block, 1, head_dim + V4_INDEX_SCALE_BYTES)


def dsa_packed_indexer_k_cache_shape(entries_per_block: int, head_dim: int) -> tuple[int, int, int]:
    """Return DeepGEMM's packed uint8 DSA block shape.

    Raw block layout: ``[all FP8 K][one FP32 scale per entry]``.
    """
    return (entries_per_block, 1, head_dim + DSA_INDEX_SCALE_BYTES)

# Shared exact-boundary payloads; Replay runtime uses auxiliary request IDs.
GDN_REPLAY_SHARED_STATE_CACHE_NAME = 'gdn_replay_shared_state'
GDN_REPLAY_SHARED_CONV_CACHE_NAME = 'gdn_replay_shared_conv'

# DeepSeek-V4.1 cache constants
V41_BLOCK_SIZE = 64
V41_SWA_ALIGNMENT = 2 * V41_BLOCK_SIZE
V41_WINDOW_SIZE = 128
V41_SWA_RING_CAPACITY = 144
V41_MAX_VERIFY_Q = 6
V41_HOT_SWA_LAYERS = 20
V41_DECODER_CUT = 20
V41_REPLICA_ROWS = V41_WINDOW_SIZE
V41_PAD_SLOT_ID = -1
V41_SWA_REPLICA_CACHE_NAME = 'v41_swa_replica_fp8'
V41_PACKED_TOKEN_DIM = V4_PACKED_TOKEN_DIM
V41_PAYLOAD_BYTES = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE
V41_SCALE_BYTES = V41_PACKED_TOKEN_DIM - V41_PAYLOAD_BYTES
V41_DEFAULT_PREFIX_CACHE_STATE_BUDGET = 1024
V41_DEFAULT_PREFILL_SAVE_ALIGNMENT = V41_SWA_ALIGNMENT
V41_WINDOW_KV_CACHE_NAME = 'v41_window_kv_fp8'
V41_COMPRESSED_KV_R1_CACHE_NAME = 'v41_compressed_kv_r1_fp8'
V41_COMPRESSED_KV_R2_CACHE_NAME = 'v41_compressed_kv_r2_fp8'
V41_INDEX_KV_R1_CACHE_NAME = 'v41_index_kv_r1'
V41_INDEX_KV_R2_CACHE_NAME = 'v41_index_kv_r2'
V41_COMPRESS_STATE_R2_CACHE_NAME = 'v41_compress_state_r2'
V41_ENGRAM_HISTORY_CACHE_NAME = 'v41_engram_history'
