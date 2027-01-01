# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch import nn

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.embedding import EmbeddingBuildSpec
from lmdeploy.pytorch.backends.linear import LinearBuildSpec
from lmdeploy.pytorch.distributed import get_dist_group, get_dist_manager, get_tp_world_rank
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader

DEFAULT_VOCAB_PADDING_SIZE = 64


def pad_vocab_size(vocab_size: int, pad_to: int = DEFAULT_VOCAB_PADDING_SIZE) -> int:
    """Pad the vocab size to the given value."""
    return ((vocab_size + pad_to - 1) // pad_to) * pad_to


class ParallelEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        padding_idx: int,
        dtype: torch.dtype = None,
        device: torch.device = None,
        is_tp: bool = False,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        layer_type: str = 'attn',
        force_dtype: torch.dtype = None,
    ):
        self.dist_ctx = get_dist_manager().current_context()
        super().__init__()

        self.is_tp = is_tp
        self.vocab_size = vocab_size
        self.padding_size = padding_size
        if padding_idx is not None:
            if padding_idx < 0:
                padding_idx = vocab_size + padding_idx
            assert padding_idx >= 0 and padding_idx < vocab_size
        self.padding_idx = padding_idx

        dist_cfg = get_dist_manager().current_config()
        _, self.rank = get_tp_world_rank(layer_type)
        self.tp, _ = dist_cfg.get_tp_by_layer(layer_type)

        dist_group = get_dist_group(layer_type=layer_type)
        self.tp_group = dist_group.gpu_group
        self.tp_rank = dist_group.rank

        if is_tp and self.tp > 1:
            self.vocab_size_padded = pad_vocab_size(self.vocab_size, self.padding_size)
            assert self.vocab_size_padded % self.tp == 0, \
                f'vocab_size_padded({self.vocab_size_padded}) must be divisible by tp({self.tp})'
            self.vocab_size_padded = self.vocab_size_padded // self.tp
        else:
            self.vocab_size_padded = self.vocab_size

        self.out_dtype = dtype
        self.start_index = self.rank * self.vocab_size_padded
        self.end_index = (self.rank + 1) * self.vocab_size_padded
        # Tied heads need FP32 storage while embedding outputs keep the model dtype.
        bm_ctx = get_build_model_context()
        if force_dtype is None and bm_ctx.fp32_lm_head and bm_ctx.tie_word_embeddings:
            force_dtype = torch.float32
        weight_dtype = force_dtype or dtype
        self.register_parameter('weight', self.create_weight(self.vocab_size_padded, hidden_size, weight_dtype, device))
        self.weight.weight_loader = self.weight_loader

        self.impl = get_backend().build_op(
            EmbeddingBuildSpec(self.start_index, self.end_index),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

        self.all_reduce = self.is_tp and self.tp > 1

    @staticmethod
    def create_weight(vocab_size: int, hidden_size: int, dtype: torch.dtype = None, device: torch.device = None):
        """Create weight."""
        if dtype is None:
            dtype = torch.float16
        if device is None:
            device = 'cuda'
        weight = torch.nn.Parameter(torch.zeros((vocab_size, hidden_size), dtype=dtype, device=device),
                                    requires_grad=False)
        return weight

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        # Module.to_empty and some device moves replace Parameter objects.
        for param in self.parameters(recurse=False):
            if not hasattr(param, 'weight_loader'):
                param.weight_loader = self.weight_loader
        return result

    def _weight_loader_tp_rowwise(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader for rowwise embedding."""
        # The last shard can be partially or entirely padding. A slice also
        # handles start_index beyond the unpadded vocabulary.
        loaded_weight = loaded_weight[self.start_index:self.end_index]
        loaded_weight = loaded_weight.to(param.device)
        param[:loaded_weight.shape[0]].data.copy_(loaded_weight)
        param[loaded_weight.shape[0]:].data.fill_(0)

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader."""
        if not self.all_reduce:
            default_weight_loader(param, loaded_weight)
            if self.padding_idx is not None:
                self.weight[self.padding_idx] = 0
        else:
            self._weight_loader_tp_rowwise(param, loaded_weight)
            if (self.padding_idx is not None and self.padding_idx >= self.start_index
                    and self.padding_idx < self.end_index):
                self.weight[self.padding_idx - self.start_index] = 0

    def forward(self, x: torch.Tensor):
        embeddings = self.impl.forward(x, self.weight, all_reduce=self.all_reduce, group=self.tp_group)
        if self.out_dtype is not None and embeddings.dtype != self.out_dtype:
            embeddings = embeddings.to(dtype=self.out_dtype)
        return embeddings


class ParallelLMHead(ParallelEmbedding):
    """LM head sharded along the vocabulary dimension."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        bias: bool = False,
        dtype: torch.dtype = None,
        device: torch.device = None,
        is_tp: bool = True,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        layer_type: str = 'attn',
    ):
        # DeepSeek/GLM and MTP construct this class without the mixin builder.
        if get_build_model_context().fp32_lm_head:
            dtype = torch.float32
        super().__init__(vocab_size=vocab_size,
                         hidden_size=hidden_size,
                         padding_idx=None,
                         dtype=dtype,
                         device=device,
                         is_tp=is_tp,
                         padding_size=padding_size,
                         layer_type=layer_type)

        if bias:
            bias_param = self.weight.new_zeros(self.vocab_size_padded)
            self.register_parameter('bias', nn.Parameter(bias_param, requires_grad=False))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter('bias', None)

        self.impl = get_backend().build_op(
            LinearBuildSpec(in_features=hidden_size,
                            out_features=self.vocab_size_padded,
                            bias=bias,
                            dtype=dtype),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

        communicator = get_dist_group(layer_type=layer_type).communicator
        self._logits_gather_workspace = None
        if self.all_reduce:
            if communicator is None:
                from lmdeploy.pytorch.backends.communicator import DeviceCommunicator
                communicator = DeviceCommunicator(self.tp_group)
            self._logits_gather_workspace = communicator.create_all_gather_workspace(
                self.tp * self.vocab_size_padded, device=self.weight.device, dtype=self.weight.dtype,
                capacity_bytes=_envs.symm_mem_lmhead_max_mb * 1024 * 1024)

        self._communicator = communicator

    def tie_weights(self, embedding: ParallelEmbedding):
        """Tie the local LM-head shard to a parallel embedding shard."""
        self.weight = embedding.weight
        if self._logits_gather_workspace is not None:
            self._logits_gather_workspace.reset(self.weight.device, self.weight.dtype)

    def _apply(self, fn, recurse=True):
        """Update the workspace after coordinated model device/dtype moves."""
        result = super()._apply(fn, recurse=recurse)
        if self._logits_gather_workspace is not None:
            self._logits_gather_workspace.reset(self.weight.device, self.weight.dtype)
        return result

    def release_gather_workspace(self):
        """Retire the optional arena after graph runners have been reset."""
        if self._logits_gather_workspace is not None:
            self._logits_gather_workspace.close()

    def prepare_gather_workspace(self):
        """Collectively re-admit the arena outside graph capture."""
        if self._logits_gather_workspace is not None:
            self._logits_gather_workspace.prepare()

    def get_local_logits(self, hidden_states: torch.Tensor):
        """Compute logits for the vocabulary shard owned by this rank."""
        if hidden_states.dtype != self.weight.dtype:
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.impl.forward(hidden_states, self.weight, self.bias)

    def all_gather_logits(self, local_logits: torch.Tensor) -> torch.Tensor:
        """All-gather full logits on every TP rank."""
        if not self.all_reduce:
            return local_logits[..., :self.vocab_size]

        gathered = self._communicator.all_gather(
            local_logits.reshape(-1, local_logits.shape[-1]), workspace=self._logits_gather_workspace)
        output_shape = local_logits.shape[:-1] + (self.tp * local_logits.shape[-1], )
        return gathered.reshape(output_shape)[..., :self.vocab_size]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute TP-local logits and all-gather them on every rank."""
        local_logits = self.get_local_logits(hidden_states)
        return self.all_gather_logits(local_logits)
