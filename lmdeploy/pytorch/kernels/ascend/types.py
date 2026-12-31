# Copyright (c) 2024, DeepLink. All rights reserved.
import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import torch
from torch import Tensor


def hccl_window_bytes():
    """HCCL uses a 200 MiB window by default.

    Do not assume a larger allocation.
    """
    try:
        mib = int(os.getenv('HCCL_BUFFSIZE', '200'))
    except ValueError:
        return 0
    return mib << 20 if 0 < mib <= 65535 else 0


class MoECommType(Enum):
    NAIVE = auto()
    ALLGATHER = auto()
    ALLTOALL = auto()
    MC2 = auto()
    DFC = auto()
    TP = auto()
    UNDEFINED = auto()

    @property
    def requires_packed_weights(self):
        return self == MoECommType.DFC

    @property
    def uses_active_mask(self):
        return self == MoECommType.MC2 or self.requires_packed_weights


@dataclass
class MoeMetadata:
    max_tokens_across_dp: int = 1
    pad_size: int = 0
    dp_size: int = 1
    tp_size: int = 1
    ep_size: int = 1
    tp_rank: int = 0
    ep_rank: int = 0
    tp_group: torch.distributed.ProcessGroup = None
    ep_group: torch.distributed.ProcessGroup = None
    moe_comm_type: MoECommType = MoECommType.UNDEFINED
    x_active_mask: torch.Tensor = None
    moe_group_name: str = None
    expert_ids_per_ep_rank: torch.Tensor = None
    router_n_groups: int = -1
    # Local SP padding is invisible to the original step metadata.
    valid_rows: int | None = None
    prequant: bool = False

    def local_rows(self, tokens: int | None, rows: int) -> int:
        if self.valid_rows is not None:
            return self.valid_rows
        if tokens is None:  # No EP split.
            return rows
        return min(rows, max(0, tokens - rows * self.tp_rank))


linear_w8a8_scale_type = torch.Tensor
dynamic_quant_scale_type = torch.Tensor

__all__ = [
    'Tensor',
    'Optional',
    'Sequence',
    'MoECommType',
    'MoeMetadata',
    'linear_w8a8_scale_type',
    'dynamic_quant_scale_type',
]
