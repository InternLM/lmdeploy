# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from deepseek-ai/DeepSeek-V4.1 inference/vision.py.
"""DeepSeek-V4.1 vision encoder (ViT) and 3x3 downsample aligner.

All 263 checkpoint parameters under ``vision.*`` (259) and ``aligner.*`` (4) — plus the 3 top-level delimiter vectors
``image_start``, ``image_end``, and ``image_newline`` owned by ``DeepseekV41ForCausalLM`` (266 total, ~0.90 GiB) — are
stored in BF16 in the DeepSeek-V4.1-Flash checkpoint.

Architecture details matching the official reference:
- Plain 32-layer bidirectional ViT (``hidden_size=1024``, ``16`` heads, ``intermediate_size=2816``, ``patch_size=14``).
- Half-split (non-interleaved) 2D RoPE in FP32 with ``rope_dim = head_dim // 2 = 32`` and ``theta = 10000.0``.
- RMSNorm with ``eps = 1e-6`` (unlike the text backbone's ``1e-20``), computed in FP32 with BF16 weights upcast to FP32.
- SwiGLU MLP (no bias, no clamp); QKV and output projections have bias.
- ``V41Aligner`` right/bottom zero-pads the ``(n_h, n_w)`` ViT grid to a multiple of ``downsample_ratio = 3``, applies
  channel-major ``F.unfold(..., 3, stride=3)``, then two linear layers with bias and exact ``F.gelu``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

VL_DELIMITER_KEYS: tuple[str, ...] = ('image_start', 'image_end', 'image_newline')


def _get_field(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    """Read the first present (non-None unless explicit) attribute/key from
    ``obj``."""
    is_map = isinstance(obj, Mapping)
    for name in names:
        if is_map:
            if name in obj:
                return obj[name]
        elif hasattr(obj, name):
            return getattr(obj, name)
    return default


@dataclass(frozen=True)
class V41VisionArgs:
    """Resolved DeepSeek-V4.1 vision/aligner/image-processor
    hyperparameters."""

    num_hidden_layers: int = 32
    hidden_size: int = 1024
    num_attention_heads: int = 16
    intermediate_size: int = 2816
    patch_size: int = 14
    rope_theta: float = 10000.0
    downsample_ratio: int = 3
    rms_norm_eps: float = 1e-6
    text_hidden_size: int = 5120
    max_image_tokens: int = 1024
    min_pixels: int = 295936
    max_wh_ratio: int | float | None = None
    image_token_id: int = 129264

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError(
                f'Invalid vision hidden_size={self.hidden_size} or num_attention_heads={self.num_attention_heads}.'
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f'vision hidden_size ({self.hidden_size}) must be divisible by '
                f'num_attention_heads ({self.num_attention_heads}).'
            )
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 4 != 0:
            raise ValueError(f'vision head_dim ({head_dim}) must be divisible by 4 for 2D RoPE.')
        if self.patch_size <= 0 or self.downsample_ratio <= 0:
            raise ValueError(
                f'patch_size ({self.patch_size}) and downsample_ratio ({self.downsample_ratio}) must be positive.'
            )
        if self.max_image_tokens < 4:
            raise ValueError(f'max_image_tokens ({self.max_image_tokens}) must be at least 4.')

    @property
    def vision_enabled(self) -> bool:
        """Return whether the vision encoder has one or more transformer
        layers."""
        return self.num_hidden_layers > 0

    @classmethod
    def from_config(cls, config: Any, text_hidden_size: int | None = None) -> V41VisionArgs:
        """Build from ``V41VisionArgs``, ``DeepseekV41Config``,
        ``DeepseekV41VisionConfig``, or ref ``ModelArgs``."""
        if isinstance(config, cls):
            return replace(config, text_hidden_size=text_hidden_size) if text_hidden_size is not None else config

        # Support top-level HF config carrying a nested ``vision_config`` and ``text_config``.
        has_nested_vision = (
            ('vision_config' in config) if isinstance(config, Mapping) else hasattr(config, 'vision_config')
        )
        root = config
        vcfg = _get_field(config, ('vision_config',)) if has_nested_vision else config
        if vcfg is None:
            raise ValueError('DeepSeek-V4.1 config does not define a vision_config.')

        tcfg = _get_field(root, ('text_config',))
        if text_hidden_size is None:
            text_hidden_size = _get_field(
                tcfg if tcfg is not None else {},
                ('hidden_size', 'dim'),
                None,
            )
        if text_hidden_size is None:
            if has_nested_vision:
                text_hidden_size = _get_field(root, ('hidden_size', 'dim'), 5120)
            else:
                text_hidden_size = _get_field(root, ('text_hidden_size', 'dim'), 5120)

        image_token_id = _get_field(root, ('image_token_id',), None)
        if image_token_id is None:
            image_token_id = _get_field(vcfg, ('image_token_id',), 129264)

        return cls(
            num_hidden_layers=int(_get_field(vcfg, ('num_hidden_layers', 'vision_n_layers'), 32)),
            hidden_size=int(_get_field(vcfg, ('hidden_size', 'vision_dim'), 1024)),
            num_attention_heads=int(_get_field(vcfg, ('num_attention_heads', 'vision_n_heads'), 16)),
            intermediate_size=int(_get_field(vcfg, ('intermediate_size', 'vision_inter_dim'), 2816)),
            patch_size=int(_get_field(vcfg, ('patch_size', 'vision_patch_size'), 14)),
            rope_theta=float(_get_field(vcfg, ('rope_theta', 'vision_rope_theta'), 10000.0)),
            downsample_ratio=int(_get_field(vcfg, ('downsample_ratio', 'vision_downsample_ratio'), 3)),
            rms_norm_eps=float(_get_field(vcfg, ('rms_norm_eps', 'vision_rms_norm_eps'), 1e-6)),
            text_hidden_size=int(text_hidden_size),
            max_image_tokens=int(_get_field(vcfg, ('max_image_tokens', 'vision_max_n_token'), 1024)),
            min_pixels=int(_get_field(vcfg, ('min_pixels', 'vision_min_pixels'), 295936)),
            max_wh_ratio=_get_field(vcfg, ('max_wh_ratio', 'vision_max_wh_ratio'), None),
            image_token_id=int(image_token_id),
        )


@lru_cache(maxsize=64)
def _get_vision_cos_sin_cpu(n_h: int, n_w: int, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cached FP32 2D RoPE cosine/sine tables on CPU."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def get_vision_cos_sin(
    n_h: int,
    n_w: int,
    dim: int,
    theta: float,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 2D RoPE ``(cos, sin)`` tables of shape ``[n_h * n_w, 1,
    dim]``."""
    cos, sin = _get_vision_cos_sin_cpu(n_h, n_w, dim, float(theta))
    if device is not None:
        dev = torch.device(device)
        if dev != cos.device:
            cos = cos.to(device=dev, non_blocking=True)
            sin = sin.to(device=dev, non_blocking=True)
    return cos, sin


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split (non-interleaved) 2D RoPE in FP32 and cast back to
    ``x.dtype``."""
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class V41VisionRMSNorm(nn.Module):
    """RMSNorm computed in FP32 with ``eps=1e-6`` and BF16-compatible weight
    parameter."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply float32 RMS normalization and cast back to input dtype."""
        dtype = x.dtype
        x_f32 = x.float()
        x_f32 = x_f32 * torch.rsqrt(x_f32.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * x_f32).to(dtype)


class V41PatchEmbed(nn.Module):
    """Linear projection of flattened ``[3, patch_size, patch_size]``
    patches."""

    def __init__(
        self,
        patch_size: int,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * patch_size**2, hidden_size, bias=True, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten image patches and project them to the vision hidden
        dimension."""
        return self.proj(x.flatten(1))


class V41VisionAttention(nn.Module):
    """Full bidirectional multi-head self-attention with 2D RoPE."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.n_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.wqkv = nn.Linear(hidden_size, 3 * hidden_size, bias=True, dtype=dtype, device=device)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary self-attention over flattened image patch tokens."""
        n = x.size(0)
        q, k, v = (t.view(n, self.n_heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        return self.wo(o.transpose(0, 1).reshape(n, -1))


class V41VisionMLP(nn.Module):
    """Bias-free SwiGLU feed-forward block matching
    ``meta/inference/vision.py``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, 2 * intermediate_size, bias=False, dtype=dtype, device=device)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the SwiGLU vision feed-forward network."""
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class V41VisionBlock(nn.Module):
    """Pre-norm ViT transformer block."""

    def __init__(
        self,
        args: V41VisionArgs,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = V41VisionRMSNorm(args.hidden_size, eps=args.rms_norm_eps, dtype=dtype, device=device)
        self.attn = V41VisionAttention(args.hidden_size, args.num_attention_heads, dtype=dtype, device=device)
        self.norm2 = V41VisionRMSNorm(args.hidden_size, eps=args.rms_norm_eps, dtype=dtype, device=device)
        self.mlp = V41VisionMLP(args.hidden_size, args.intermediate_size, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Run one vision transformer block with pre-norm attention and MLP."""
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


def _load_module_weights(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    prefix: str = '',
) -> set[str]:
    """Strictly load ``(name, tensor)`` pairs into ``module``, returning
    original loaded keys."""
    params_dict = dict(module.named_parameters())
    loaded: set[str] = set()
    for name, tensor in weights:
        if prefix:
            if not name.startswith(prefix):
                raise ValueError(f'Expected weight name starting with {prefix!r}, got {name!r}.')
            local_name = name[len(prefix):]
        else:
            local_name = name
        if local_name not in params_dict:
            raise ValueError(f'Unexpected {type(module).__name__} checkpoint weight: {name!r}.')
        load_weight(params_dict[local_name], tensor)
        loaded.add(name)
    return loaded


class V41VisionModel(nn.Module):
    """DeepSeek-V4.1 ViT: full bidirectional attention over one image with 2D
    RoPE."""

    _MAX_ROPE_CACHE = 8

    def __init__(
        self,
        config: Any,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.args = V41VisionArgs.from_config(config)
        self.dtype = torch.bfloat16 if dtype is None else dtype
        self.rope_dim = self.args.hidden_size // self.args.num_attention_heads // 2
        self.rope_theta = self.args.rope_theta
        self.patch_embed = V41PatchEmbed(
            self.args.patch_size, self.args.hidden_size, dtype=self.dtype, device=device
        )
        self.blocks = nn.ModuleList(
            [V41VisionBlock(self.args, dtype=self.dtype, device=device) for _ in range(self.args.num_hidden_layers)]
        )
        self.norm = V41VisionRMSNorm(
            self.args.hidden_size, eps=self.args.rms_norm_eps, dtype=self.dtype, device=device
        )
        self._rope_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.requires_grad_(False)

    def _apply(self, fn, recurse: bool = True):
        # Drop cached device-resident RoPE tables on .to('cpu'/'meta') / sleep transitions.
        """Override Module._apply to invalidate cached 2D rotary embeddings."""
        self._rope_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def clear_cache(self) -> None:
        """Release cached device-resident 2D RoPE tables."""
        self._rope_cache.clear()

    def _get_cos_sin(self, n_h: int, n_w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return or build cached 2D rotary cosine and sine tables for a
        grid."""
        key = (n_h, n_w, device)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        cos_sin = get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta, device=device)
        if len(self._rope_cache) >= self._MAX_ROPE_CACHE:
            self._rope_cache.pop(next(iter(self._rope_cache)))
        self._rope_cache[key] = cos_sin
        return cos_sin

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        """Encode one image's patches ``[n_h * n_w, 3, P, P]`` (or ``[n_h *
        n_w, 3*P*P]``) -> ``[n_h * n_w, D]``."""
        if n_h <= 0 or n_w <= 0:
            raise ValueError(f'Vision grid must be positive, got ({n_h}, {n_w}).')
        expected_patches = n_h * n_w
        if patches.size(0) != expected_patches:
            raise ValueError(f'Expected {expected_patches} patches for grid ({n_h}, {n_w}), got {patches.size(0)}.')
        weight_dtype = self.patch_embed.proj.weight.dtype
        if patches.dtype != weight_dtype:
            patches = patches.to(dtype=weight_dtype)
        x = self.patch_embed(patches)
        cos, sin = self._get_cos_sin(n_h, n_w, x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)

    def forward_batch(
        self,
        pixel_values: torch.Tensor,
        grids: Sequence[tuple[int, int]],
    ) -> list[torch.Tensor]:
        """Encode a packed batch of images independently (no cross-image
        attention)."""
        outputs: list[torch.Tensor] = []
        cursor = 0
        for n_h, n_w in grids:
            count = n_h * n_w
            end = cursor + count
            if end > pixel_values.size(0):
                raise ValueError(
                    f'Packed pixel_values too short: need at least {end} patches for grids {list(grids)}, '
                    f'got {pixel_values.size(0)}.'
                )
            outputs.append(self.forward(pixel_values[cursor:end], n_h, n_w))
            cursor = end
        if cursor != pixel_values.size(0):
            raise ValueError(
                f'Packed pixel_values length mismatch: consumed {cursor} patches, got {pixel_values.size(0)}.'
            )
        return outputs

    def expected_weight_names(self, prefix: str = 'vision.') -> set[str]:
        """Return exact checkpoint parameter names owned by this module."""
        return {f'{prefix}{name}' for name, _ in self.named_parameters()}

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], prefix: str = '') -> set[str]:
        """Load checkpoint weights (optionally stripping ``prefix``, e.g.
        ``'vision.'``)."""
        return _load_module_weights(self, weights, prefix=prefix)


class V41Aligner(nn.Module):
    """3x3 spatial-unfold projector mapping ViT features into the LLM hidden
    dimension."""

    def __init__(
        self,
        config: Any,
        text_hidden_size: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.args = V41VisionArgs.from_config(config, text_hidden_size=text_hidden_size)
        self.dtype = torch.bfloat16 if dtype is None else dtype
        self.downsample_ratio = self.args.downsample_ratio
        in_dim = self.args.hidden_size * self.downsample_ratio**2
        out_dim = self.args.text_hidden_size
        self.w1 = nn.Linear(in_dim, out_dim, bias=True, dtype=self.dtype, device=device)
        self.w2 = nn.Linear(out_dim, out_dim, bias=True, dtype=self.dtype, device=device)
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        """Project ``[n_h * n_w, vision_dim]`` -> ``[ceil(n_h / r) * ceil(n_w /
        r), text_dim]``."""
        if n_h <= 0 or n_w <= 0:
            raise ValueError(f'Aligner grid must be positive, got ({n_h}, {n_w}).')
        if x.size(0) != n_h * n_w:
            raise ValueError(f'Expected {n_h * n_w} tokens for grid ({n_h}, {n_w}), got {x.size(0)}.')
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))

    def expected_weight_names(self, prefix: str = 'aligner.') -> set[str]:
        """Return exact checkpoint parameter names owned by this module."""
        return {f'{prefix}{name}' for name, _ in self.named_parameters()}

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], prefix: str = '') -> set[str]:
        """Load checkpoint weights (optionally stripping ``prefix``, e.g.
        ``'aligner.'``)."""
        return _load_module_weights(self, weights, prefix=prefix)


def expected_vl_weight_names(config: Any) -> set[str]:
    """Return all checkpoint keys for ``vision.*``, ``aligner.*``, and
    ``image_{start,end,newline}``."""
    args = V41VisionArgs.from_config(config)
    names = set(VL_DELIMITER_KEYS)
    names.update((
        'vision.patch_embed.proj.weight',
        'vision.patch_embed.proj.bias',
        'vision.norm.weight',
        'aligner.w1.weight',
        'aligner.w1.bias',
        'aligner.w2.weight',
        'aligner.w2.bias',
    ))
    for idx in range(args.num_hidden_layers):
        prefix = f'vision.blocks.{idx}'
        names.update((
            f'{prefix}.norm1.weight',
            f'{prefix}.norm2.weight',
            f'{prefix}.attn.wqkv.weight',
            f'{prefix}.attn.wqkv.bias',
            f'{prefix}.attn.wo.weight',
            f'{prefix}.attn.wo.bias',
            f'{prefix}.mlp.w1.weight',
            f'{prefix}.mlp.w2.weight',
        ))
    return names


def build_image_span_embeddings(
    embeds: torch.Tensor,
    types: torch.Tensor,
    image_start: torch.Tensor,
    image_end: torch.Tensor,
    image_newline: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Assemble ``[types.numel(), dim]`` image-span embeddings with learned
    delimiter vectors.

    ``types`` uses the token-type codes from ``image_processor`` (``0=IMAGE_START``, ``1=IMAGE``,
    ``2=IMAGE_NEW_LINE``, ``3=IMAGE_END``).
    """
    dtype = embeds.dtype if out_dtype is None else out_dtype
    device = embeds.device
    types_dev = types.to(device=device)
    # Boolean advanced indexing would materialize a data-dependent nonzero
    # result on CUDA. Gather from a fixed table of delimiters and patch rows.
    delimiters = torch.stack([image_start, image_newline, image_end]).reshape(3, -1)
    table = torch.cat((delimiters.to(device=device, dtype=dtype), embeds.to(dtype=dtype)))
    patches = types_dev == 1
    index = torch.where(patches, patches.cumsum(0) + 2, (types_dev.long() - 1).clamp(0, 2))
    span = table.index_select(0, index)
    return span


__all__ = [
    'VL_DELIMITER_KEYS',
    'V41Aligner',
    'V41PatchEmbed',
    'V41VisionArgs',
    'V41VisionAttention',
    'V41VisionBlock',
    'V41VisionMLP',
    'V41VisionModel',
    'V41VisionRMSNorm',
    'apply_rotary',
    'build_image_span_embeddings',
    'expected_vl_weight_names',
    'get_vision_cos_sin',
]
