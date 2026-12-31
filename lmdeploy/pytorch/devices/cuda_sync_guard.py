# Copyright (c) OpenMMLab. All rights reserved.
"""Opt-in checks for accidental host waits in the decode producer."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import RLock

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_ERROR = 'Forbidden CUDA host synchronization in decode hot path'
_scope = ContextVar('cuda_sync_guard', default=None)
_lock = RLock()
_users = 0
_patches = None


def _cpu_destination(args, kwargs):
    """Return whether a tensor transfer target resolves to a CPU device."""
    device = kwargs.get('device', args[0] if args else kwargs.get('other'))
    if isinstance(device, torch.Tensor):
        device = device.device
    return isinstance(device, (str, torch.device)) and torch.device(device).type == 'cpu'


class _SyncDispatchMode(TorchDispatchMode):
    """Catch dispatcher calls that bypass Python Tensor method patches."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        scope = _scope.get()
        if scope and scope[0] and func is torch.ops.aten.copy_.default:
            dst, src = args[:2]
            async_copy = args[2] if len(args) > 2 else kwargs.get('non_blocking', False)
            # CPU reference kernels also copy between ordinary CPU tensors.
            # Only registered source storage represents a simulated D2H.
            simulated = (scope[1] and scope[2] and src.device.type == 'cpu'
                         and src.untyped_storage().data_ptr() in scope[2])
            if not async_copy and dst.device.type == 'cpu' and (src.is_cuda or simulated):
                raise RuntimeError(_ERROR)
        if scope and scope[0] and args and (func is torch.ops.aten._local_scalar_dense.default
                                           or func is torch.ops.aten._to_copy.default):
            if (scope[1] or args[0].is_cuda) and (
                    func is torch.ops.aten._local_scalar_dense.default or _cpu_destination((), kwargs)):
                raise RuntimeError(_ERROR)
        return func(*args, **kwargs)


def _patch(stack, owner, name):
    """Monkey-patch a synchronization entrypoint to raise when guarded."""
    original = getattr(owner, name)

    @wraps(original)
    def checked(*args, **kwargs):
        scope = _scope.get()
        if scope is not None:
            if owner is not torch.Tensor:
                raise RuntimeError(_ERROR)
            strict, all_tensors, _ = scope
            if strict and (args[0].is_cuda or all_tensors):
                if name != 'to' or _cpu_destination(args[1:], kwargs):
                    raise RuntimeError(_ERROR)
        return original(*args, **kwargs)

    # Some Python classes inherit a C-extension descriptor. Remove the
    # override on exit instead of shadowing the inherited method permanently.
    if name in vars(owner):
        stack.callback(setattr, owner, name, original)
    else:
        stack.callback(delattr, owner, name)
    setattr(owner, name, checked)


@contextmanager
def forbid_cuda_sync(strict_tensor_sync: bool = True, *, guard_all_tensors: bool = False,
                     guarded_cpu_sources: tuple[torch.Tensor, ...] = ()):
    """Reject host waits in this context, including optional CPU stand-ins.

    In CPU tests, pass guarded_cpu_sources to mark simulated device storage (including its views) for copy_ checks
    without banning CPU scratch copies. Python checks are context-local. PyTorch's CUDA debug mode is process-wide, so
    use this diagnostic around isolated producer tests, outside output waits. Nested and overlapping guards share one
    set of patches.
    """
    global _users, _patches
    sources = frozenset(t.untyped_storage().data_ptr() for t in guarded_cpu_sources)
    with _lock:
        if not _users:
            with ExitStack() as stack:
                if torch.cuda.is_available():
                    stack.callback(torch.cuda.set_sync_debug_mode, torch.cuda.get_sync_debug_mode())
                    torch.cuda.set_sync_debug_mode('error')
                for owner in (torch.cuda, torch.cuda.Stream, torch.cuda.Event):
                    _patch(stack, owner, 'synchronize')
                # Python scalar conversions bypass Tensor.item's descriptor.
                for method in ('item', 'tolist', 'cpu', 'numpy', 'to', '__bool__', '__int__', '__float__', '__index__'):
                    _patch(stack, torch.Tensor, method)
                _patches = stack.pop_all()
        _users += 1
    strict_tensor_sync = strict_tensor_sync or guard_all_tensors
    token = _scope.set((strict_tensor_sync, guard_all_tensors, sources))
    try:
        if strict_tensor_sync:
            with _SyncDispatchMode():
                yield
        else:
            yield
    finally:
        _scope.reset(token)
        with _lock:
            _users -= 1
            if not _users:
                _patches.close()
                _patches = None
