# Copyright (c) OpenMMLab. All rights reserved.
import functools
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from lmdeploy.pytorch.config import (
    BackendConfig,
    CacheConfig,
    ModelConfig,
    normalize_cudagraph_capture_batch_sizes,
)
from lmdeploy.pytorch.model_inputs import StepContext


@dataclass
class GraphRunnerMeta:
    padding_batch_size: int = None


@functools.lru_cache
def _get_capture_batch_size_impl(max_batches: int):
    """Capture batch size."""
    ret = []
    batch_size = 1
    while batch_size < max_batches:
        ret.append(batch_size)
        batch_size *= 2
    ret.append(max_batches)
    return ret


_preparing_prefill: ContextVar[bool] = ContextVar('graph_runner_preparing_prefill', default=False)


@contextmanager
def prefill_preparation_scope():
    """Mark ModelAgent-controlled graph-runner prefill warmup.

    Only ModelAgent warmup enters this scope, during startup or an explicit graph refresh.

    The CUDA runner may build missing piecewise plans here. Serving-time dummy ranks never capture.
    """
    token = _preparing_prefill.set(True)
    try:
        yield
    finally:
        _preparing_prefill.reset(token)


def is_preparing_prefill() -> bool:
    """Return whether ModelAgent prefill preparation is active."""
    return _preparing_prefill.get()


class GraphRunner:
    """Graph runner."""

    def __init__(self, model: torch.nn.Module, model_config: ModelConfig, cache_config: CacheConfig,
                 backend_config: BackendConfig, device: torch.device, **kwargs):
        self.model = model
        self.ctx_mgr = model.ctx_mgr
        self.device = device
        self.model_config = model_config
        self.cache_config = cache_config
        self.backend_config = backend_config
        self._runner_meta = GraphRunnerMeta()

    def __call__(self, **kwargs):
        """Call graph runner forward."""
        return self.model(**kwargs)

    def get_decode_warmup_variants(self) -> tuple[dict, ...]:
        """Model input overrides for each decode warmup bucket."""
        return ({},)

    def get_model(self):
        """Get model."""
        return self.model

    def get_logits(self, hidden_states: torch.Tensor):
        """Get logits of model output."""
        if not hasattr(self.model, 'get_logits'):
            return hidden_states
        return self.model.get_logits(hidden_states)

    def prepare_inputs_for_generation(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor = None,
        context: StepContext = None,
    ):
        """Prepare inputs."""
        return self.model.prepare_inputs_for_generation(
            past_key_values,
            inputs_embeds,
            context,
        )

    def update_model_metas(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor = None,
        context: StepContext = None,
    ):
        """Prepare inputs."""
        if hasattr(self.model, 'update_model_metas'):
            return self.model.update_model_metas(
                past_key_values,
                inputs_embeds,
                context,
            )

        return None

    def get_input_processor(self):
        """Get input processor."""
        if hasattr(self.model, 'get_input_processor'):
            return self.model.get_input_processor()
        else:
            return None

    def reset(self):
        """Remove all graphs to prevent hanging on exit."""
        self._runner_meta.padding_batch_size = None

    def get_meta(self):
        """Get graphrunner meta."""
        return self._runner_meta

    def update_inputs(self, inputs):
        return inputs

    def get_capture_batch_sizes(self) -> list[int]:
        """Capture batch sizes."""
        if self.cache_config.cudagraph_capture_batch_sizes is not None:
            self.cache_config.cudagraph_capture_batch_sizes = normalize_cudagraph_capture_batch_sizes(
                self.cache_config.cudagraph_capture_batch_sizes, self.cache_config.max_batches)
            return self.cache_config.cudagraph_capture_batch_sizes
        return _get_capture_batch_size_impl(self.cache_config.max_batches)

    def get_prefill_warmup_token_sizes(self) -> list[int]:
        """Return extra single-batch token sizes to warm up before serving."""
        return []


# Copyright (c) OpenMMLab. All rights reserved.
from collections import OrderedDict, deque


class DecodeGraphCachePolicy:
    """Bound candidate history and admit recurring decode shapes into a
    worker's graph cache."""

    def __init__(self, capacity: int, min_uses: int):
        self.capacity = capacity
        self.min_uses = max(1, min_uses)
        # Only serving-time captures are evictable. Warmup graphs stay resident.
        self._resident: OrderedDict[tuple, int] = OrderedDict()
        self._candidates: OrderedDict[tuple, deque[int]] = OrderedDict()
        self._step = 0

    def hit(self, key: tuple):
        self._step += 1
        if key in self._resident:
            self._resident[key] = self._step
            self._resident.move_to_end(key)

    def admit(self, key: tuple, num_resident: int, warmup: bool) -> tuple[bool, tuple | None]:
        """Return whether to capture a miss and which resident graph it may
        replace."""
        self._step += 1
        if warmup or self.capacity <= 0:
            return num_resident < self.capacity, None

        history = self._candidates.get(key)
        if history is None:
            if len(self._candidates) == self.capacity:
                self._candidates.popitem(last=False)
            history = deque(maxlen=self.min_uses)
            self._candidates[key] = history
        self._candidates.move_to_end(key)
        history.append(self._step)
        if len(history) < self.min_uses:
            return False, None
        if num_resident < self.capacity:
            return True, None
        oldest = next(iter(self._resident), None)
        if oldest is not None and self._resident[oldest] < history[0]:
            return True, oldest
        return False, None

    def captured(self, key: tuple, warmup: bool):
        self._candidates.pop(key, None)
        if not warmup:
            self._resident[key] = self._step

    def evicted(self, key: tuple):
        del self._resident[key]

    def clear(self):
        self._resident.clear()
        self._candidates.clear()
        self._step = 0
