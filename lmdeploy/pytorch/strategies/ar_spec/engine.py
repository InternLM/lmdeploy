# Copyright (c) OpenMMLab. All rights reserved.
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig

from ..base.engine import EngineStrategy


class ARSpecEngineStrategy(EngineStrategy):
    """AR Engine Strategy."""

    def __init__(self, scheduler_config: SchedulerConfig, cache_config: CacheConfig, num_spec_tokens: int,
                 *, draft_uses_anchor: bool = False) -> None:
        self.scheduler_config = scheduler_config
        self.cache_config = cache_config
        self.num_spec_tokens = num_spec_tokens
        self.draft_uses_anchor = draft_uses_anchor

    def get_prealloc_size(self, is_decoding: bool):
        """Get prealloc_size."""
        if not is_decoding:
            # P writes the full DFlash query [anchor, mask, ...] after the prompt.
            return self.get_num_decode_tokens() if self.draft_uses_anchor else self.num_spec_tokens
        prealloc = self.scheduler_config.prefill_interval * self.get_num_decode_tokens()
        return max(prealloc, self.get_num_required_tokens())

    def get_num_loops(self, is_decoding: bool) -> int:
        """Get num_loops."""
        return self.scheduler_config.prefill_interval if is_decoding else 1

    def get_num_decode_tokens(self) -> int:
        """Get num_decode_tokens."""
        return self.num_spec_tokens + 1

    def get_num_required_tokens(self) -> int:
        """Get num_required_tokens."""
        # Verifier and draft each write up to N+1 rows through the same page table.
        return 2 * self.get_num_decode_tokens()
