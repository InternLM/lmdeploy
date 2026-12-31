# Copyright (c) OpenMMLab. All rights reserved.
# Modified from: https://github.com/vllm-project/vllm
import inspect

import torch
from torch import distributed as dist

from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

_MiB = 1024 * 1024
_MAX_TOKEN_NUM = 2048

# Empirical FlashInfer fusion limits used by vLLM:
# https://github.com/vllm-project/vllm/blob/main/vllm/compilation/passes/fusion/allreduce_rms_fusion.py
# The separate token cap bounds each process-group workspace.
_FUSION_MAX_SIZE = {
    90: {
        2: 64 * _MiB,
        4: 4 * _MiB,
        8: 4 * _MiB,
    },
    100: {
        2: 64 * _MiB,
        4: 32 * _MiB,
        8: 4 * _MiB,
    },
    103: {
        2: 64 * _MiB,
        4: 64 * _MiB,
        8: 4 * _MiB,
    },
}
_ONE_SHOT_MAX_SIZE = {
    90: {
        2: 32 * _MiB,
        4: 2 * _MiB,
        8: _MiB // 2,
    },
    100: {
        2: 32 * _MiB,
        4: 4 * _MiB,
        8: _MiB,
    },
    103: {
        2: 32 * _MiB,
        4: 4 * _MiB,
        8: 2 * _MiB,
    },
}


class FlashInferAllReduce:
    """FlashInfer all-reduce operations for one distributed group."""

    def __init__(self, group: dist.ProcessGroup):
        """Initialize lazy FlashInfer state for ``group``."""
        self.group = group
        self._comm = None
        self._workspace = None
        self._hidden_dim = None
        self._dtype = None
        self._disabled = False
        self._supports_fp32_acc = False
        self._world_size = dist.get_world_size(group)
        major, minor = torch.cuda.get_device_capability()
        self._device_capability = major * 10 + minor
        self._max_size = _FUSION_MAX_SIZE.get(self._device_capability, {}).get(self._world_size, 0)
        self._one_shot_max_size = _ONE_SHOT_MAX_SIZE.get(self._device_capability, {}).get(self._world_size, 0)

    def _disable(self, reason):
        """Disable this backend after a process-group-wide setup failure."""
        self._disabled = True
        logger.warning(
            f'Disabling FlashInfer all-reduce for this process group: {reason}')

    def _initialize(self) -> bool:
        """Load and validate the optional FlashInfer communication API."""
        if self._disabled:
            return False
        if self._comm is not None:
            return True
        message = 'FlashInfer all-reduce fusion requires flashinfer-python with the unified comm API.'
        try:
            import flashinfer.comm as comm
            from flashinfer.comm.cuda_ipc import cudart
            if not (hasattr(comm, 'allreduce_fusion') and hasattr(
                    comm, 'create_allreduce_fusion_workspace')):
                raise ImportError(message)

            # Resolve FlashInfer's CUDA runtime before TileLang loads its
            # libcudart shim, which the lazy loader could otherwise select.
            cudart.cudaSetDevice(torch.cuda.current_device())
        except Exception as e:
            self._disable(e)
            return False
        self._comm = comm
        try:
            self._supports_fp32_acc = 'fp32_acc' in inspect.signature(comm.allreduce_fusion).parameters
        except (TypeError, ValueError):
            self._supports_fp32_acc = False
        return True

    def is_available(self) -> bool:
        """Whether the fused collective implementation is available."""
        return self._max_size > 0 and self._initialize()

    def supports(self, dtype: torch.dtype) -> bool:
        """Whether this group can handle the given dtype."""
        return dtype in (torch.float16, torch.bfloat16) and self.is_available()

    def _supports_input(self, input: torch.Tensor) -> bool:
        """Whether a flattened input satisfies the FlashInfer launch limits."""
        return (input.nbytes <= self._max_size
                and input.size(0) <= _MAX_TOKEN_NUM
                and input.is_contiguous()
                and self.supports(input.dtype))

    def _vote_workspace_ready(self, local_ok: int, input_device: torch.device) -> int:
        """Vote ``MIN`` across the process group before publishing a new
        workspace."""
        if self._world_size <= 1 or not dist.is_available() or not dist.is_initialized():
            return int(bool(local_ok))
        vote_group = getattr(self.group, 'cpu_group', None) or self.group
        try:
            backend = str(dist.get_backend(vote_group)).lower()
        except Exception:
            backend = 'gloo'
        vote_device = input_device if (backend == 'nccl' and input_device.type == 'cuda') else torch.device('cpu')
        try:
            flag = torch.tensor([int(bool(local_ok))], dtype=torch.int32, device=vote_device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=vote_group)
            return int(flag.item())
        except Exception as e:
            logger.warning(f'FlashInfer all-reduce workspace collective vote failed: {e}')
            return 0

    def _get_workspace(self, input: torch.Tensor):
        """Return the workspace for the input shape and dtype."""
        if self._disabled:
            return None
        hidden_dim = input.size(-1)
        if self._workspace is not None:
            # A TP group can serve projections with different widths/dtypes.
            # Preserve the existing workspace (including captured addresses)
            # and let incompatible inputs use the process-group fallback.
            if self._hidden_dim != hidden_dim or self._dtype != input.dtype:
                return None
            return self._workspace

        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None

        rank = dist.get_rank(self.group)
        max_token_num = min(_MAX_TOKEN_NUM, self._max_size // input[0].nbytes)
        workspace = None
        local_error = None
        try:
            workspace = self._comm.create_allreduce_fusion_workspace(
                backend='trtllm',
                world_size=self._world_size,
                rank=rank,
                max_token_num=max_token_num,
                hidden_dim=hidden_dim,
                dtype=input.dtype,
                group=self.group,
            )
            if workspace is None:
                raise RuntimeError('workspace creation returned None')
            local_ok = 1
        except Exception as e:
            local_error = e
            local_ok = 0

        if self._vote_workspace_ready(local_ok, input.device) == 0:
            if workspace is not None:
                try:
                    workspace.destroy()
                except Exception as destroy_err:
                    logger.warning(f'Failed to destroy FlashInfer workspace after collective abort: {destroy_err}')
            reason = (f'workspace initialization failed: {local_error}'
                      if local_error is not None
                      else 'workspace initialization failed on peer rank')
            self._disable(reason)
            return None

        self._workspace = workspace
        self._hidden_dim = hidden_dim
        self._dtype = input.dtype
        logger.info(
            f'FlashInfer all-reduce workspace initialized: rank={rank}, world_size={self._world_size}, '
            f'max_token_num={max_token_num}, hidden_dim={hidden_dim}')
        return self._workspace

    def all_reduce_(self, input: torch.Tensor) -> bool:
        """All-reduce ``input`` in place, returning whether it was handled."""
        if input.dim() < 2 or not input.is_contiguous():
            return False
        input_2d = input.flatten(0, -2)
        if not self._supports_input(input_2d):
            return False

        workspace = self._get_workspace(input_2d)
        if workspace is None:
            return False
        use_oneshot = (input_2d.nbytes <= self._one_shot_max_size
                       or input_2d.size(0) <= self._world_size)
        extra_kwargs = {'fp32_acc': True} if self._supports_fp32_acc else {}
        output = self._comm.allreduce_fusion(
            input=input_2d,
            output=input_2d,
            workspace=workspace,
            pattern=self._comm.AllReduceFusionPattern.kAllReduce,
            launch_with_pdl=True,
            trigger_completion_at_end=True,
            use_oneshot=use_oneshot,
            **extra_kwargs,
        )
        if output is not input_2d:
            input_2d.copy_(output)
        return True

    def fused_all_reduce_residual_rms_norm(self,
                                           input: torch.Tensor,
                                           residual: torch.Tensor,
                                           weight: torch.Tensor,
                                           eps: float):
        """Fuse all-reduce, residual addition and RMSNorm when supported."""
        if weight.dtype != input.dtype:
            return None
        input_2d = input.flatten(0, -2)
        residual_2d = residual.flatten(0, -2)
        if (not self._supports_input(input_2d)
                or not residual_2d.is_contiguous()
                or not weight.is_contiguous()):
            return None

        workspace = self._get_workspace(input_2d)
        if workspace is None:
            return None
        norm_out = torch.empty_like(input_2d)
        residual_out = torch.empty_like(residual_2d)
        extra_kwargs = {'fp32_acc': True} if self._supports_fp32_acc else {}
        self._comm.allreduce_fusion(
            input=input_2d,
            workspace=workspace,
            pattern=self._comm.AllReduceFusionPattern.kARResidualRMSNorm,
            launch_with_pdl=True,
            # Keep completion conservative; early signaling requires separate
            # validation for the one-shot and two-shot paths.
            trigger_completion_at_end=True,
            use_oneshot=(input_2d.nbytes <= self._one_shot_max_size
                         or input_2d.size(0) <= self._world_size),
            residual_in=residual_2d,
            residual_out=residual_out,
            norm_out=norm_out,
            rms_gamma=weight,
            rms_eps=eps,
            **extra_kwargs,
        )
        return norm_out.view_as(input), residual_out.view_as(residual)

    def close(self):
        """Release the group-bound FlashInfer workspace."""
        if self._workspace is not None:
            self._workspace.destroy()
            self._workspace = None
