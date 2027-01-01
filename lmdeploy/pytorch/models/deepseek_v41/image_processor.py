# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from deepseek-ai/DeepSeek-V4.1 inference/image_processor.py.
"""DeepSeek-V4.1 image preprocessing.

An image becomes an ``n_vit_h x n_vit_w`` patch grid for the ViT and an ``n_llm_h x n_llm_w`` token grid after the 3x3
aligner downsample, which the LLM sees as::

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every one of those positions carries ``image_token_id`` (``129264``) in ``input_ids``; only the token type distinguishes
them (``TEXT = -1`` outside image spans). The ``IMAGE`` slots are filled with aligner rows in reading order.
"""

from __future__ import annotations

import base64
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps

from .vision import V41VisionArgs

TEXT: int = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass
class ImageInput:
    """Single expanded image span within a tokenized prompt (matches
    ``meta/inference/image_processor.py``)."""

    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    types: torch.Tensor

    @property
    def num_tokens(self) -> int:
        """Return the total number of visual tokens in this processed image
        input."""
        return int(self.types.numel())


@dataclass
class ProcessedV41Image:
    """Preprocessed image tensors, patch/LLM grid dimensions, and per-token
    layout."""

    pixel_values: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    n_llm_h: int
    n_llm_w: int
    token_types: torch.Tensor
    num_tokens: int
    image_grid_thw: torch.Tensor


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    """Return total LLM token count for an ``n_llm_h x n_llm_w`` aligned grid
    (including delimiters)."""
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(
    height: int | float,
    width: int | float,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int]:
    """Largest aspect-preserving pixel size whose token grid still fits in
    ``max_n_token``."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:  # very tall: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def safe_resize(
    height: int | float,
    width: int | float,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
    """Shrink the pixel size until the image costs at most ``max_n_token`` LLM
    tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def load_image_bytes(record: Mapping[str, Any]) -> bytes:
    """Load image bytes from raw/base64 data, an Anthropic source, URL, or
    path."""
    data = record.get('data')
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        return base64.b64decode(data)

    source = record.get('source')
    if isinstance(source, Mapping):
        if source.get('data') is not None:
            return base64.b64decode(source['data'])
        if source.get('url'):
            return load_image_bytes({'url': source['url']})

    url = record.get('url')
    if isinstance(url, str) and url:
        if url.startswith('data:'):
            header, _, payload = url.partition(',')
            if ';base64' not in header:
                raise ValueError(f'Unsupported data URL encoding: {header}')
            return base64.b64decode(payload)
        if url.startswith(('http://', 'https://')):
            with urlopen(url, timeout=30) as response:
                return response.read()
        with open(url, 'rb') as file:
            return file.read()

    raise ValueError(f'Cannot load image from record: {list(record.keys())}')


def open_rgb_image(image_or_record: Image.Image | bytes | bytearray | Mapping[str, Any]) -> Image.Image:
    """Convert a PIL image, raw bytes, or image record dict into an RGB
    ``PIL.Image.Image``."""
    if isinstance(image_or_record, Image.Image):
        return image_or_record.convert('RGB')
    if isinstance(image_or_record, Mapping):
        data = image_or_record.get('data')
        if isinstance(data, Image.Image):
            return data.convert('RGB')
        raw = load_image_bytes(image_or_record)
    elif isinstance(image_or_record, (bytes, bytearray)):
        raw = bytes(image_or_record)
    else:
        raise TypeError(f'Unsupported image input type: {type(image_or_record).__name__}.')
    with Image.open(io.BytesIO(raw)) as source:
        return source.convert('RGB')


def plan_image_grid(width: int, height: int, args: Any) -> tuple[int, int, int, int]:
    """Resize plan ``(n_llm_h, n_llm_w, best_height, best_width)`` for an image
    of size ``(width, height)``."""
    if width <= 0 or height <= 0:
        raise ValueError(f'Image dimensions must be positive, got ({width}, {height}).')
    cfg = V41VisionArgs.from_config(args)
    p = cfg.patch_size
    w: int | float = width
    h: int | float = height
    if cfg.max_wh_ratio is not None and w > h * cfg.max_wh_ratio:
        w = h * cfg.max_wh_ratio
    if 0 < w * h < cfg.min_pixels:
        ratio = (cfg.min_pixels / (w * h)) ** 0.5
        w = int(w * ratio)
        h = int(h * ratio)
    best_width = math.ceil(w / p) * p
    best_height = math.ceil(h / p) * p
    return safe_resize(h, w, best_height, best_width, p, cfg.downsample_ratio, cfg.max_image_tokens)


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    """Default layout: the aligner grid in reading order, one ``IMAGE_NEW_LINE`` per row."""
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def load_image(
    record: Image.Image | bytes | bytearray | Mapping[str, Any],
    args: Any,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, int, int, int, int]:
    """Load and transform one image (or record) into ViT patches ``[n_vit_h *
    n_vit_w, 3, P, P]``."""
    cfg = V41VisionArgs.from_config(args)
    p = cfg.patch_size
    image = open_rgb_image(record)
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, cfg)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if cfg.max_wh_ratio is not None and image.width >= cfg.max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(dtype)
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def _unwrap_hf_tokenizer(tokenizer: Any) -> Any:
    """Unwrap LMDeploy ``Tokenizer`` / ``HuggingFaceTokenizer`` wrappers to the
    inner HF tokenizer."""
    cur = tokenizer
    for _ in range(3):
        if hasattr(cur, 'convert_tokens_to_ids') or hasattr(cur, 'backend_tokenizer'):
            return cur
        inner = getattr(cur, 'model', None)
        if inner is None:
            break
        cur = inner
    return cur


class V41ImageProcessor:
    """Standalone DeepSeek-V4.1 image preprocessor matching
    ``meta/inference/image_processor.py``."""

    def __init__(
        self,
        config: Any = None,
        *,
        patch_size: int = 14,
        downsample_ratio: int = 3,
        max_image_tokens: int = 1024,
        min_pixels: int = 295936,
        max_wh_ratio: int | float | None = None,
        image_token_id: int = 129264,
        vision_enabled: bool | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if config is not None:
            self.args = V41VisionArgs.from_config(config)
            self.vision_enabled = self.args.vision_enabled if vision_enabled is None else bool(vision_enabled)
        else:
            self.args = V41VisionArgs(
                num_hidden_layers=32 if vision_enabled is not False else 0,
                patch_size=patch_size,
                downsample_ratio=downsample_ratio,
                max_image_tokens=max_image_tokens,
                min_pixels=min_pixels,
                max_wh_ratio=max_wh_ratio,
                image_token_id=image_token_id,
            )
            self.vision_enabled = self.args.vision_enabled
        self.dtype = dtype

    @classmethod
    def from_config(cls, config: Any, dtype: torch.dtype = torch.bfloat16) -> V41ImageProcessor:
        """Construct a V41ImageProcessor instance from a HuggingFace model
        config."""
        return cls(config=config, dtype=dtype)

    @property
    def image_token_id(self) -> int:
        """Return the special token ID representing image placeholder
        tokens."""
        return self.args.image_token_id

    @property
    def patch_size(self) -> int:
        """Return the vision encoder patch size in pixels."""
        return self.args.patch_size

    @property
    def downsample_ratio(self) -> int:
        """Return the spatial downsampling ratio of the vision projector."""
        return self.args.downsample_ratio

    def plan_grid(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Return ``(n_llm_h, n_llm_w, best_height, best_width)``."""
        return plan_image_grid(width, height, self.args)

    def process_image(
        self,
        image_or_record: Image.Image | bytes | bytearray | Mapping[str, Any],
        dtype: torch.dtype | None = None,
    ) -> ProcessedV41Image:
        """Transform a single PIL image, raw bytes, or record dict into
        ``ProcessedV41Image``."""
        target_dtype = self.dtype if dtype is None else dtype
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(image_or_record, self.args, dtype=target_dtype)
        types = image_token_types(n_llm_h, n_llm_w)
        return ProcessedV41Image(
            pixel_values=patches,
            n_vit_h=n_vit_h,
            n_vit_w=n_vit_w,
            n_llm_h=n_llm_h,
            n_llm_w=n_llm_w,
            token_types=types,
            num_tokens=int(types.numel()),
            image_grid_thw=torch.tensor([1, n_vit_h, n_vit_w], dtype=torch.int64),
        )

    def process_images(
        self,
        images: Sequence[Image.Image | bytes | bytearray | Mapping[str, Any]],
        dtype: torch.dtype | None = None,
    ) -> list[ProcessedV41Image]:
        """Transform a sequence of images independently."""
        return [self.process_image(img, dtype=dtype) for img in images]

    def __call__(
        self,
        images: Image.Image | bytes | bytearray | Mapping[str, Any] | Sequence[Any],
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Pack one or more images into batched pixel/grid/layout tensors."""
        if isinstance(images, (Image.Image, bytes, bytearray, Mapping)):
            items = [images]
        else:
            items = list(images)
        target_dtype = self.dtype if dtype is None else dtype
        processed = self.process_images(items, dtype=target_dtype)
        p = self.patch_size
        if processed:
            pixel_values = torch.cat([item.pixel_values for item in processed], dim=0).contiguous()
            image_grid_thw = torch.stack([item.image_grid_thw for item in processed], dim=0)
            llm_grid_hw = torch.tensor([[item.n_llm_h, item.n_llm_w] for item in processed], dtype=torch.int64)
        else:
            pixel_values = torch.empty((0, 3, p, p), dtype=target_dtype)
            image_grid_thw = torch.empty((0, 3), dtype=torch.int64)
            llm_grid_hw = torch.empty((0, 2), dtype=torch.int64)
        return {
            'pixel_values': pixel_values,
            'image_grid_thw': image_grid_thw,
            'llm_grid_hw': llm_grid_hw,
            'num_image_tokens': [item.num_tokens for item in processed],
            'token_types': [item.token_types for item in processed],
            'image_token_id': self.image_token_id,
        }

    def build_token_layout(
        self,
        prompt_tokens: Sequence[int],
        processed_images: Sequence[ProcessedV41Image],
        *,
        expanded: bool = False,
    ) -> tuple[list[int], list[int], list[tuple[int, int]], list[ImageInput]]:
        """Expand single ``image_token_id`` placeholders, or validate pre-
        expanded spans."""
        image_token_id = self.image_token_id
        if expanded:
            if processed_images and not self.vision_enabled:
                raise ValueError(
                    'The model config has no vision tower (num_hidden_layers == 0) but the prompt contains images'
                )
            tokens = [int(tok) for tok in prompt_tokens]
            n = len(tokens)
            token_types = [TEXT] * n
            offsets: list[tuple[int, int]] = []
            image_inputs: list[ImageInput] = []
            cursor = 0
            for idx, item in enumerate(processed_images):
                while cursor < n and tokens[cursor] != image_token_id:
                    cursor += 1
                if cursor >= n:
                    raise ValueError(
                        f'image_tokens_expanded: expected {len(processed_images)} image spans, '
                        f'but found only {idx} in input_ids.'
                    )
                start = cursor
                end = start + item.num_tokens
                if end > n or any(tokens[pos] != image_token_id for pos in range(start, end)):
                    actual_end = start
                    while actual_end < n and tokens[actual_end] == image_token_id:
                        actual_end += 1
                    raise ValueError(
                        f'image_tokens_expanded: image[{idx}] at offset {start} expected {item.num_tokens} '
                        f'image tokens, got {actual_end - start} consecutive tokens.'
                    )
                image_inputs.append(ImageInput(start, item.pixel_values, item.n_vit_h, item.n_vit_w, item.token_types))
                token_types[start:end] = item.token_types.tolist()
                offsets.append((start, end))
                cursor = end
            for pos in range(cursor, n):
                if tokens[pos] == image_token_id:
                    extra = sum(1 for tok in tokens[cursor:] if tok == image_token_id)
                    raise ValueError(
                        f'image_tokens_expanded: found {extra} unexpected image token(s) '
                        f'starting at offset {pos} after {len(processed_images)} image(s).'
                    )
            return tokens, token_types, offsets, image_inputs

        num_placeholders = sum(1 for tok in prompt_tokens if tok == image_token_id)
        if num_placeholders != len(processed_images):
            raise ValueError(f'Found {num_placeholders} image tokens but got {len(processed_images)} images')
        if num_placeholders and not self.vision_enabled:
            raise ValueError(
                'The model config has no vision tower (num_hidden_layers == 0) but the prompt contains images'
            )

        tokens = []
        token_types = []
        offsets = []
        image_inputs = []
        image_iter = iter(processed_images)
        for tok in prompt_tokens:
            if tok != image_token_id:
                tokens.append(int(tok))
                token_types.append(TEXT)
                continue
            item = next(image_iter)
            start = len(tokens)
            image_inputs.append(ImageInput(start, item.pixel_values, item.n_vit_h, item.n_vit_w, item.token_types))
            tokens.extend([image_token_id] * item.num_tokens)
            token_types.extend(item.token_types.tolist())
            offsets.append((start, len(tokens)))
        return tokens, token_types, offsets, image_inputs

    def prepare_vl_inputs(
        self,
        prompt: str | Sequence[int],
        images: Sequence[Any],
        tokenizer: Any = None,
    ) -> tuple[list[int], list[int], list[ImageInput] | None]:
        """Tokenize ``prompt`` (preserving control spans for ``_Prompt``) and
        expand image spans."""
        from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER, _Prompt, tokenize_prompt

        image_token_id = self.image_token_id
        if tokenizer is not None:
            hf_tok = _unwrap_hf_tokenizer(tokenizer)
            if hasattr(hf_tok, 'convert_tokens_to_ids'):
                placeholder_id = hf_tok.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
                unk_id = getattr(hf_tok, 'unk_token_id', None)
                if placeholder_id is not None and placeholder_id != unk_id:
                    assert placeholder_id == image_token_id, (placeholder_id, image_token_id)

        if isinstance(prompt, str):
            if tokenizer is None:
                raise ValueError('tokenizer is required when prompt is a string.')
            prompt_tokens: list[int] = (
                tokenize_prompt(prompt, tokenizer) if isinstance(prompt, _Prompt) else list(tokenizer.encode(prompt))
            )
        else:
            prompt_tokens = [int(tok) for tok in prompt]

        num_placeholders = sum(1 for tok in prompt_tokens if tok == image_token_id)
        if num_placeholders != len(images):
            raise ValueError(f'Found {num_placeholders} image tokens but got {len(images)} images')
        if num_placeholders and not self.vision_enabled:
            raise ValueError(
                'The model config has no vision tower (num_hidden_layers == 0) but the prompt contains images'
            )

        processed = self.process_images(images) if num_placeholders else []
        tokens, token_types, _, image_inputs = self.build_token_layout(prompt_tokens, processed)
        return tokens, token_types, image_inputs or None


def prepare_vl_inputs(
    prompt: str | Sequence[int],
    images: Sequence[Any],
    tokenizer: Any,
    args: Any,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[int], list[int], list[ImageInput] | None]:
    """Functional wrapper matching
    ``meta/inference/image_processor.prepare_vl_inputs``."""
    processor = V41ImageProcessor.from_config(args, dtype=dtype)
    return processor.prepare_vl_inputs(prompt, images, tokenizer)


__all__ = [
    'IMAGE',
    'IMAGE_END',
    'IMAGE_NEW_LINE',
    'IMAGE_START',
    'TEXT',
    'ImageInput',
    'ProcessedV41Image',
    'V41ImageProcessor',
    'image_token_types',
    'llm_grid',
    'load_image',
    'load_image_bytes',
    'num_image_tokens',
    'open_rgb_image',
    'plan_image_grid',
    'prepare_vl_inputs',
    'safe_resize',
    'solve_resize_ratio',
]
