# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/vision.py.
"""DeepSeek-V4.1 vision tower and aligner with checkpoint-compatible names."""

from functools import lru_cache
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


@lru_cache(8)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    """Build cached two-dimensional rotary frequencies for a patch grid."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate vision query or key channels in floating-point precision."""
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class RMSNorm(nn.Module):
    """Normalize vision channels with a checkpoint-compatible scale."""
    def __init__(self, dim: int, eps: float = 1e-6, device=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return RMS-normalized patch features."""
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class PatchEmbed(nn.Module):
    """Project flattened RGB patches into vision hidden states."""
    def __init__(self, args, dtype=None, device=None):
        super().__init__()
        self.proj = nn.Linear(3 * args.vision_patch_size**2, args.vision_dim, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed one flattened sequence of image patches."""
        return self.proj(x.flatten(1))


class Attention(nn.Module):
    """Apply bidirectional patch attention with two-dimensional RoPE."""
    def __init__(self, args, dtype=None, device=None):
        super().__init__()
        self.n_heads = args.vision_n_heads
        self.head_dim = args.vision_dim // args.vision_n_heads
        self.wqkv = nn.Linear(args.vision_dim, 3 * args.vision_dim, dtype=dtype, device=device)
        self.wo = nn.Linear(args.vision_dim, args.vision_dim, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Attend across every patch in the image grid."""
        n = x.size(0)
        q, k, v = (t.view(n, self.n_heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        return self.wo(o.transpose(0, 1).reshape(n, -1))


class MLP(nn.Module):
    """Use a gated feed-forward projection for vision patches."""
    def __init__(self, args, dtype=None, device=None):
        super().__init__()
        self.w1 = nn.Linear(args.vision_dim, 2 * args.vision_inter_dim, bias=False, dtype=dtype, device=device)
        self.w2 = nn.Linear(args.vision_inter_dim, args.vision_dim, bias=False, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the vision gated MLP."""
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    """Combine patch attention and the gated MLP with residual paths."""
    def __init__(self, args, dtype=None, device=None):
        super().__init__()
        self.norm1 = RMSNorm(args.vision_dim, device=device)
        self.attn = Attention(args, dtype=dtype, device=device)
        self.norm2 = RMSNorm(args.vision_dim, device=device)
        self.mlp = MLP(args, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Run one vision transformer block."""
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """DeepSeek ViT: full bidirectional attention over one image with 2D RoPE."""

    def __init__(self, args, dtype=None, device=None):
        super().__init__()
        self.rope_dim = args.vision_dim // args.vision_n_heads // 2
        self.rope_theta = args.vision_rope_theta
        self.patch_embed = PatchEmbed(args, dtype=dtype, device=device)
        self.blocks = nn.ModuleList([Block(args, dtype=dtype, device=device) for _ in range(args.vision_n_layers)])
        self.norm = RMSNorm(args.vision_dim, device=device)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        """Encode one patch grid and return one feature per patch."""
        x = self.patch_embed(patches)
        if patches.size(0) != n_h * n_w:
            raise ValueError(f'Vision patch count {patches.size(0)} does not match grid {n_h}x{n_w}.')
        cos, sin = get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        cos = cos.to(device=x.device)
        sin = sin.to(device=x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class Aligner(nn.Module):
    """Downsample and project vision features into text hidden width."""
    def __init__(self, args, dtype=None, device=None):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio
        in_dim = args.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, args.dim, dtype=dtype, device=device)
        self.w2 = nn.Linear(args.dim, args.dim, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        """Group neighboring patch features into text image embeddings."""
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))


def build_vision_args(config):
    """Translate official nested HF fields while preserving reference names."""
    def field(source, name):
        """Read a nested configuration field from a dict or object."""
        return source[name] if isinstance(source, dict) else getattr(source, name)

    vision = field(config, 'vision_config')
    text = field(config, 'text_config')
    return SimpleNamespace(
        vision_patch_size=field(vision, 'patch_size'),
        vision_dim=field(vision, 'hidden_size'),
        vision_n_heads=field(vision, 'num_attention_heads'),
        vision_n_layers=field(vision, 'num_hidden_layers'),
        vision_inter_dim=field(vision, 'intermediate_size'),
        vision_rope_theta=field(vision, 'rope_theta'),
        vision_downsample_ratio=field(vision, 'downsample_ratio'),
        dim=field(text, 'hidden_size'),
    )
