# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.distributed as dist


class DistGatherScalar:
    """Distribute value gather."""

    def __init__(self, val, size: int, device: str = 'cpu', group: dist.ProcessGroup = None):
        self.val = val
        self.device = device
        self.group = group

        send = torch.tensor([val], device=device)
        self.all_vals = send.new_empty((size, *send.shape[1:]))
        self.worker = dist.all_gather_into_tensor(self.all_vals,
                                                  send,
                                                  group=group,
                                                  async_op=True)

    async def async_wait(self, timeout: float = 0.001):
        while not self.worker.is_completed():
            await asyncio.sleep(timeout)
        self.worker.wait()
        return self.all_vals


@dataclass
class DPForwardMeta:
    """Local scalar metadata to be gathered across DP ranks."""

    is_decoding: bool
    is_dummy: bool
    num_tokens: int
    is_sleeping: bool
    batch_size: int
    max_kv_seqlen: int
    draft_num_tokens: int | None = None
    enable_microbatch: bool | None = None
    block_query_ready: bool = False

    post_cut_num_tokens: int | None = None
    num_decode_seqs: int = 0
    is_mixed_batch: bool = False
    num_final_prefill_seqs: int = 0

    MIXED_FIELDS: ClassVar[tuple[str, ...]] = (
        'post_cut_num_tokens', 'num_decode_seqs', 'is_mixed_batch', 'num_final_prefill_seqs')
    BASE_FIELDS: ClassVar[tuple[str, ...]] = (
        'is_decoding',
        'is_dummy',
        'num_tokens',
        'is_sleeping',
        'batch_size',
        'max_kv_seqlen',
    )
    SPEC_FIELDS: ClassVar[tuple[str, ...]] = (
        'draft_num_tokens',
    )
    BLOCK_FIELDS: ClassVar[tuple[str, ...]] = ('block_query_ready',)
    MICRO_BATCH_FIELDS: ClassVar[tuple[str, ...]] = ('enable_microbatch', )

    @classmethod
    def field_names(cls, *, is_spec_enabled: bool, is_microbatch_enabled: bool,
                    is_block_spec_enabled: bool = False, is_mixed_enabled: bool = False) -> tuple[str, ...]:
        """Get the serialization schema for DP forward metadata."""
        field_names = cls.BASE_FIELDS
        if is_spec_enabled:
            field_names += cls.SPEC_FIELDS
        if is_block_spec_enabled:
            field_names += cls.BLOCK_FIELDS
        if is_microbatch_enabled:
            field_names += cls.MICRO_BATCH_FIELDS
        if is_mixed_enabled:
            field_names += cls.MIXED_FIELDS
        return field_names

    def values(self, *, is_spec_enabled: bool, is_microbatch_enabled: bool,
               is_block_spec_enabled: bool = False, is_mixed_enabled: bool = False) -> list[int]:
        """Serialize local metadata for scalar all-gather."""
        raw_values = {
            'post_cut_num_tokens': self.num_tokens if self.post_cut_num_tokens is None else self.post_cut_num_tokens,
            'num_decode_seqs': self.num_decode_seqs,
            'is_mixed_batch': int(self.is_mixed_batch),
            'num_final_prefill_seqs': self.num_final_prefill_seqs,
            'is_decoding': int(self.is_decoding),
            'is_dummy': int(self.is_dummy),
            'num_tokens': self.num_tokens,
            'is_sleeping': int(self.is_sleeping),
            'batch_size': self.batch_size,
            'max_kv_seqlen': self.max_kv_seqlen,
            'draft_num_tokens': self.draft_num_tokens if self.draft_num_tokens is not None else self.num_tokens,
            'enable_microbatch': int(self.enable_microbatch or False),
            'block_query_ready': int(self.block_query_ready),
        }
        return [
            int(raw_values[name])
            for name in self.field_names(
                is_spec_enabled=is_spec_enabled,
                is_microbatch_enabled=is_microbatch_enabled,
                is_block_spec_enabled=is_block_spec_enabled, is_mixed_enabled=is_mixed_enabled,
            )
        ]


@dataclass
class GatheredDPForwardMeta:
    """Named DP metadata after scalar all-gather."""

    is_decoding: torch.Tensor
    is_dummy: torch.Tensor
    num_tokens: torch.Tensor
    is_sleeping: torch.Tensor
    batch_size: torch.Tensor
    max_kv_seqlen: torch.Tensor
    draft_num_tokens: torch.Tensor | None = None
    enable_microbatch: torch.Tensor | None = None
    block_query_ready: torch.Tensor | None = None
    post_cut_num_tokens: torch.Tensor | None = None
    num_decode_seqs: torch.Tensor | None = None
    is_mixed_batch: torch.Tensor | None = None
    num_final_prefill_seqs: torch.Tensor | None = None

    @property
    def any_mixed_batch(self):
        return self.is_mixed_batch is not None and bool(self.is_mixed_batch.any())

    @property
    def all_post_cut_num_tokens(self):
        return self.post_cut_num_tokens.tolist()

    @property
    def all_num_decode_seqs(self):
        return self.num_decode_seqs.tolist()

    @property
    def all_num_final_prefill_seqs(self):
        return self.num_final_prefill_seqs.tolist()

    @classmethod
    def from_values(cls, values: torch.Tensor, *, is_spec_enabled: bool, is_microbatch_enabled: bool,
                    is_block_spec_enabled: bool = False, is_mixed_enabled: bool = False):
        """Deserialize gathered scalar values into named tensors."""
        field_names = DPForwardMeta.field_names(
            is_spec_enabled=is_spec_enabled,
            is_microbatch_enabled=is_microbatch_enabled,
            is_block_spec_enabled=is_block_spec_enabled, is_mixed_enabled=is_mixed_enabled,
        )
        columns = dict(zip(field_names, values.unbind(dim=1)))
        return cls(**columns)

    @property
    def global_is_decoding(self):
        """Whether all DP ranks are decoding."""
        return self.is_decoding.all().item()

    @property
    def is_all_dummy(self):
        """Whether all DP ranks have dummy inputs."""
        return self.is_dummy.all().item()

    @property
    def is_all_sleeping(self):
        """Whether all DP ranks are sleeping."""
        return self.is_sleeping.all().item()

    @property
    def all_batch_sizes(self):
        """Batch size on each DP rank."""
        return self.batch_size.tolist()

    @property
    def all_num_tokens(self):
        """Main model token count on each DP rank."""
        return self.num_tokens.tolist()

    @property
    def all_draft_num_tokens(self):
        """Draft model token count on each DP rank."""
        assert self.draft_num_tokens is not None
        return self.draft_num_tokens.tolist()

    @property
    def global_enable_microbatch(self):
        """Whether all DP ranks enable microbatch for this forward."""
        assert self.enable_microbatch is not None
        return self.enable_microbatch.all().item()
