# Copyright (c) OpenMMLab. All rights reserved.
import enum
import math
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from lmdeploy.pytorch.disagg.config import (
    DistServeEngineConfig,
    DistServeNVLinkConfig,
    DistServeRDMAConfig,
    DistServeTCPConfig,
)
from lmdeploy.pytorch.prefix_cache_state import MultimodalSpan


class MigrationProtocol(enum.Enum):
    """Migration Transport Protocol.

    Attributes:
        RDMA: IB or RoCEv1/v2.
        NVLINK: High device-to-device link.

    Warning: By now, only `GPU Directed RDMA` is supported in DistServe.
        We preserve several protocol and will be implemented in the future.
    """

    TCP = enum.auto()
    RDMA = enum.auto()
    NVLINK = enum.auto()


class DistServeConnectionStatus(enum.Enum):
    # TODO(JimyMa): Add more connection failure handler
    SUCCESS = enum.auto()
    FAIL = enum.auto()


class DistServeInitRequest(BaseModel):
    local_engine_id: str
    local_engine_config: DistServeEngineConfig

    remote_engine_id: str
    remote_engine_config: DistServeEngineConfig

    protocol: MigrationProtocol

    rank: int | None = None

    tcp_config: DistServeTCPConfig | None = None
    rdma_config: DistServeRDMAConfig | None = None
    nvlink_config: DistServeNVLinkConfig | None = None


class DistServeEngineEndpointInfo(BaseModel):
    zmq_address: str


class DistServeCachePoolInfo(BaseModel):
    """Serializable physical layout of one registered cache pool."""

    shape: tuple[int, ...]
    dtype: str
    element_size: int
    entry_axis: int
    group: Literal['target', 'draft', 'state', 'auxiliary', 'legacy_state'] = 'target'


class DistServeKVTransferEndpointInfo(BaseModel):
    protocol: MigrationProtocol
    endpoint_info: str
    cache_pools: tuple[DistServeCachePoolInfo, ...] | None = None
    version: int = 1
    cache_schema: str = ''
    # Older peers omit these. New v2 peers can detect swapped TP shards
    # even when their physical layouts and execution schemas are identical.
    tp_rank: int | None = Field(default=None, ge=0)
    engine_epoch: str | None = None


class DistServeInitResponse(BaseModel):
    status: DistServeConnectionStatus
    # the control plane initialization feedback
    engine_endpoint_info: DistServeEngineEndpointInfo
    # the KVCache Transfer initialization feedback
    # To ensure generality (where endpoint_info can be initialization information
    # for different media such as RDMA, NVLink, etc.), we use a string (str) to
    # store this information.
    kvtransfer_endpoint_info: list[DistServeKVTransferEndpointInfo]


class DistServeConnectionRequest(BaseModel):
    protocol: MigrationProtocol
    remote_engine_id: str
    remote_engine_endpoint_info: DistServeEngineEndpointInfo
    remote_kvtransfer_endpoint_info: list[DistServeKVTransferEndpointInfo]


class DistServeConnectionResponse(BaseModel):
    status: DistServeConnectionStatus


class PDProposal(BaseModel):
    """Conditional DFlash2 distributions for the first Decode verification."""

    candidate_ids: list[list[int]]
    candidate_probs: list[list[float]]
    features: list[float] | None = None

    def validate_for(self, drafts, top_k, vocab_size, adaptive):
        if len(self.candidate_ids) != len(drafts) or len(self.candidate_probs) != len(drafts):
            raise ValueError('PD proposal length mismatch.')
        # The selector clips log odds before converting to the wire format.
        if adaptive != (self.features is not None) or (adaptive and (
                len(self.features) != len(drafts) or any(not -40 <= x <= 40 for x in self.features))):
            raise ValueError('Invalid PD adaptive features.')
        # q is restored as float32. A positive JSON number can underflow to zero.
        min_positive = 2**-149
        for token, ids, probs in zip(drafts, self.candidate_ids, self.candidate_probs):
            if (len(ids) != top_k or len(probs) != top_k or len(set(ids)) != top_k
                    or any(i < 0 or i >= vocab_size for i in ids)
                    or any(not 0 <= p <= 1 for p in probs) or not math.isclose(sum(probs), 1., abs_tol=1e-5)
                    or token not in ids or probs[ids.index(token)] < min_positive):
                raise ValueError('Invalid PD conditional proposal.')


class PDHandoff(BaseModel):
    """One immutable export, valid only within its source engine incarnation.

    Block IDs address target and draft pools. Compact state IDs are per attention rank; auxiliary and legacy slots
    belong to the request, not the block table. P has computed the entire prompt and sampled the first output. D's first
    forward consumes that output and verifies the drafts; drafts are not committed output tokens.

    D initially uses the expanded prompt IDs, content identities and continuation positions below. Its frontend retains
    the original request and materializes media only for local recomputation. Media tensors never travel in the handoff.
    """

    version: Literal[4] = 4
    transfer_id: str
    engine_epoch: str
    session_id: int = 0
    cache_schema: str
    prompt_digest: str
    prompt_token_count: int = Field(gt=0)
    valid_token_count: int = Field(ge=0)
    first_token_id: int = Field(ge=0)
    draft_token_ids: list[int] = Field(default_factory=list)
    proposal: PDProposal | None = None
    random_seed: int
    random_offset: int = Field(ge=0)
    # Preserve engine rows as (values, token IDs); response assembly converts them to dictionaries.
    first_token_logprobs: list[tuple[list[float], list[int]]] | None = None
    model_meta: dict | None = None
    multimodal_spans: list[MultimodalSpan] = Field(default_factory=list)
    # After the complete prompt, all three MROPE axes advance as token index + delta.
    mrope_position_delta: int | None = None
    # Reused prompt tokens on P, excluding this request's P-to-D transfer.
    prefill_cached_tokens: int = Field(default=0, ge=0)
    block_size: int = Field(gt=0)
    block_ids: list[int]
    state_ids: list[int] = Field(default_factory=list)
    auxiliary_id: int | None = None
    legacy_state_id: int | None = None

    def first_token_finishes(self, sampling_param) -> bool:
        """Use the same stopping decision for admission and delivery."""
        return sampling_param.max_new_tokens <= 1 or self.first_token_id in sampling_param.stop_words

    def validate_state_layout(self, attn_tp: int, *, compact: bool):
        """Require a complete state description before acquiring transfer
        holds."""
        if compact:
            if len(self.state_ids) != attn_tp or self.auxiliary_id is None or self.legacy_state_id is not None:
                raise ValueError('Compact PD handoff requires one state ID per attention TP rank and an auxiliary ID.')
        elif self.state_ids or self.auxiliary_id is not None:
            raise ValueError('Non-compact PD handoff cannot contain compact state IDs.')

    @model_validator(mode='after')
    def validate_boundary(self):
        if self.valid_token_count != self.prompt_token_count:
            raise ValueError('PD must export the complete prompt cache.')
        if self.random_offset != self.prompt_token_count + 1:
            raise ValueError('PD sampling must resume after exactly one generated token.')
        for span in self.multimodal_spans:
            if (not (0 <= span.start < span.end <= self.prompt_token_count)
                    or not span.modality or not span.content_hash):
                raise ValueError('PD multimodal spans must identify content within the complete prompt.')
        if self.mrope_position_delta is not None and self.prompt_token_count + self.mrope_position_delta <= 0:
            raise ValueError('PD continuation positions must follow the complete prompt.')
        if any(token < 0 for token in self.draft_token_ids):
            raise ValueError('PD draft token IDs must be nonnegative.')
        if self.prefill_cached_tokens > self.valid_token_count:
            raise ValueError('PD cache hits cannot exceed the exported prefix.')
        # Local prefix reuse reduces D's copy plan, not P's complete source block table.
        expected = (self.valid_token_count + self.block_size - 1) // self.block_size
        if len(self.block_ids) != expected:
            raise ValueError('PD block table must describe exactly the exported prefix.')
        ids = self.block_ids + self.state_ids
        ids.extend(i for i in (self.auxiliary_id, self.legacy_state_id) if i is not None)
        if any(i < 0 for i in ids):
            raise ValueError('PD resource IDs must be nonnegative.')
        return self


class PDControlRequest(BaseModel):
    """Bind source grants and receiver aborts to a transfer and its
    incarnations."""

    action: Literal['claim', 'renew', 'revoke', 'revoke_unclaimed', 'release', 'abort']
    transfer_id: str
    engine_epoch: str
    receiver_epoch: str = ''
    # Unique within receiver_epoch. Router revocations do not name a receiver.
    receiver_seq_id: int | None = None
    receiver_engine_id: str = ''
    reason: str = ''


class MigrationRequest(BaseModel):
    protocol: MigrationProtocol

    remote_engine_id: str
    remote_session_id: int
    remote_token_id: int = 0
    remote_block_ids: list[int] = Field(default_factory=list)
    handoff: PDHandoff | None = None
    # P's complete prompt, with media placeholders already expanded. D validates it against the handoff.
    prompt_token_ids: list[int] | None = None
    prompt_text: str | None = None

    is_dummy_prefill: bool = False


class DistServeCacheFreeRequest(BaseModel):
    remote_engine_id: str
    remote_session_id: int


class DistServeDropConnectionRequest(BaseModel):
    engine_id: str
    remote_engine_id: str
    engine_epoch: str = ''
    remote_engine_epoch: str = ''
