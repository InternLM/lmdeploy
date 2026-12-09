# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/image_processor.py.
"""Pure image resizing and patch layout for the V4.1 vision tower."""

import math

import numpy as np
import torch
from PIL import Image, ImageOps

TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(height: int, width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
    return (math.ceil((height // patch_size) / downsample_ratio),
            math.ceil((width // patch_size) / downsample_ratio))


def _solve_resize_ratio(height: int, width: int, patch_size: int, downsample_ratio: int,
                        max_tokens: int) -> tuple[int, int]:
    ratio = height / width
    max_w = math.sqrt((max_tokens - 2) / ratio + 0.25) - 0.5
    max_h = max_w * ratio
    cell = patch_size * downsample_ratio
    if max_w < 1.0:
        return (max_tokens - 2) // 2 * cell, cell
    if max_h < 1.0:
        return cell, (max_tokens - 3) * cell
    scale = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
    return (math.floor(height * scale / patch_size) * patch_size,
            math.floor(width * scale / patch_size) * patch_size)


def plan_image_grid(width: int, height: int, config) -> tuple[int, int, int, int]:
    """Return LLM grid and resized pixel dimensions."""
    if width < 1 or height < 1:
        raise ValueError('Image width and height must be positive.')
    p = config.patch_size
    ratio = config.downsample_ratio
    max_tokens = config.max_image_tokens
    max_wh_ratio = getattr(config, 'max_wh_ratio', None)
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = height * max_wh_ratio
    if width * height < config.min_pixels:
        scale = (config.min_pixels / (width * height))**0.5
        width = int(width * scale)
        height = int(height * scale)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    n_h, n_w = llm_grid(best_height, best_width, p, ratio)
    if num_image_tokens(n_h, n_w) > max_tokens:
        best_height, best_width = _solve_resize_ratio(height, width, p, ratio, max_tokens)
        n_h, n_w = llm_grid(best_height, best_width, p, ratio)
    if best_height < p or best_width < p or num_image_tokens(n_h, n_w) > max_tokens:
        raise ValueError('Image cannot fit configured token budget.')
    return n_h, n_w, best_height, best_width


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.long)


def prepare_image(image: Image.Image, config, dtype: torch.dtype = torch.bfloat16):
    """Return ViT patches, grid dimensions and image-span token types."""
    if not isinstance(image, Image.Image):
        raise TypeError('image must be a PIL image.')
    p = config.patch_size
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, config)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    image = image.convert('RGB')
    max_wh_ratio = getattr(config, 'max_wh_ratio', None)
    if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    pixels = ((pixels - 0.5) / 0.5).to(dtype)
    patches = pixels.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4)
    patches = patches.reshape(n_vit_h * n_vit_w, 3, p, p)
    return patches, n_vit_h, n_vit_w, image_token_types(n_llm_h, n_llm_w)
