# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/model.py (Compressor).
"""Reference V4.1 ratio-one/two compressor with explicit request slots."""

import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float, device=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        return (self.weight.float() * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)).to(dtype)


class CompressedGroupState:
    """Position-indexed ring of groups keyed by stable request slots.

    Retaining a verification window plus its preceding partial group allows rejection to rewind by absolute position
    without reading rejected tokens.
    """

    def __init__(self, num_slots: int, ratio: int, head_dim: int, device=None):
        if num_slots < 1 or ratio < 2 or head_dim < 1:
            raise ValueError('Invalid compressed group state geometry.')
        shape = (num_slots, ratio, head_dim)
        self.kv = torch.zeros(shape, dtype=torch.float32, device=device)
        self.score = torch.full(shape, -torch.inf, dtype=torch.float32, device=device)
        self.filled = torch.zeros((num_slots, ratio), dtype=torch.bool, device=device)

    @classmethod
    def from_cache_tensor(cls, cache: torch.Tensor, ratio: int):
        """View LMDeploy's persistent state cache without allocating a copy."""
        if cache.ndim != 3 or cache.size(1) < 2 * ratio or cache.size(1) % (2 * ratio):
            raise ValueError('Invalid V4.1 compressor state-cache shape.')
        capacity = cache.size(1) // 2
        state = cls.__new__(cls)
        state.kv = cache[:, :capacity]
        state.score = cache[:, capacity:]
        # Scheduler-owned slots are reused; position-zero writes reset them.
        # A nonzero chunk start requires its preceding state to be retained.
        state.filled = None
        return state


class V41Compressor(nn.Module):
    """Emit one latent at each completed group, matching official pooling."""

    def __init__(self, dim: int, head_dim: int, ratio: int, eps: float, dtype=torch.bfloat16, device=None):
        super().__init__()
        if ratio not in (1, 2):
            raise ValueError('V4.1 compressed layers require ratio 1 or 2.')
        self.compress_ratio = ratio
        self.head_dim = head_dim
        projection_dtype = torch.float32 if ratio > 1 else dtype
        self.wkv = nn.Linear(dim, head_dim, bias=False, dtype=projection_dtype, device=device)
        if ratio > 1:
            self.wgate = nn.Linear(dim, head_dim, bias=False, dtype=torch.float32, device=device)
        self.norm = RMSNorm(head_dim, eps, device=device)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, state_ids: torch.Tensor,
                state: CompressedGroupState | None = None):
        """Return (latents, emitting token indices) for flattened request
        tokens.

        Tokens of each request must appear in order. ``positions`` are absolute
        positions, and ``state_ids`` identify persistent slots across chunks.
        """
        if x.ndim != 2 or positions.shape != (x.size(0),) or state_ids.shape != positions.shape:
            raise ValueError('Compressor expects flat tokens, positions and state IDs.')
        ratio = self.compress_ratio
        kv = self.wkv(x.float() if ratio > 1 else x)
        if ratio == 1:
            return self.norm(kv), torch.arange(x.size(0), device=x.device)
        if state is None:
            raise ValueError('Ratio-two compression needs persistent partial-group state.')
        if state.kv.device != x.device:
            raise ValueError('Partial-group state must be on the same device as tokens.')
        score = self.wgate(x.float())
        output = []
        indices = []
        for token_index in range(x.size(0)):
            position = int(positions[token_index])
            slot = int(state_ids[token_index])
            if slot < -1 or slot >= state.kv.size(0) or position < 0:
                raise ValueError('Invalid compressor slot or position.')
            member = position % ratio
            if slot == -1:
                # Warm-up and idle DP rows have no request state. Keep group
                # output/RoPE alignment, but never read or write a live slot.
                if member == ratio - 1:
                    output.append(x.new_zeros(self.head_dim))
                    indices.append(token_index)
                continue
            ring_index = position % state.kv.size(1)
            group_start = ring_index - member
            group = slice(group_start, group_start + ratio)
            if member == 0 and state.filled is not None:
                state.filled[slot, group].zero_()
            elif member > 0 and state.filled is not None and not bool(
                    state.filled[slot, group_start:ring_index].all()):
                raise ValueError('Missing earlier token of a compressed group; restore or replay its state.')
            state.kv[slot, ring_index].copy_(kv[token_index])
            state.score[slot, ring_index].copy_(score[token_index])
            if state.filled is not None:
                state.filled[slot, ring_index] = True
            if member == ratio - 1:
                pooled = (state.kv[slot, group] * state.score[slot, group].softmax(dim=0)).sum(dim=0)
                output.append(pooled.to(x.dtype))
                indices.append(token_index)
        if not output:
            return x.new_empty((0, self.head_dim)), positions.new_empty((0,))
        return self.norm(torch.stack(output)), torch.tensor(indices, device=x.device, dtype=torch.long)
