# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import contextlib
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.distributed as dist

from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

# Safety watchdog for future-callback waits: normal collectives finish in <1 ms
# and cancel the timer without firing, while a dropped C++ Future callback is
# caught within this interval instead of silently hanging forever.
_FUTURE_CALLBACK_CHECK_INTERVAL = 0.5
_FUTURE_CALLBACK_CONFIRM_INTERVAL = 0.01
_FUTURE_STALL_WARN_INTERVAL = 30.0


async def wait_dist_work(work, timeout: float = 0.001) -> None:
    """Await a torch.distributed async Work without timer polling when possible."""
    is_completed = getattr(work, 'is_completed', None)
    if callable(is_completed) and is_completed():
        work.wait()
        return

    get_future = getattr(work, 'get_future', None)
    torch_fut = None
    if callable(get_future):
        try:
            torch_fut = get_future()
        except (NotImplementedError, RuntimeError):
            torch_fut = None

    if torch_fut is not None:
        if not torch_fut.done():
            add_cb = getattr(torch_fut, 'add_done_callback', None)
            if callable(add_cb):
                loop = asyncio.get_running_loop()
                aio_fut = loop.create_future()
                watchdog_handle = None
                callback_invoked = False
                seen_done_without_cb = False
                seen_work_done_pending_fut = False
                wait_start = loop.time()
                next_warn_at = wait_start + _FUTURE_STALL_WARN_INTERVAL

                def _resolve(fut):
                    if aio_fut.done():
                        return
                    try:
                        if hasattr(fut, 'value'):
                            fut.value()
                        elif hasattr(fut, 'result'):
                            fut.result()
                    except BaseException as exc:
                        aio_fut.set_exception(exc)
                    else:
                        aio_fut.set_result(None)

                def _on_done(fut):
                    nonlocal callback_invoked
                    callback_invoked = True
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_resolve, fut)

                def _watchdog():
                    nonlocal watchdog_handle, next_warn_at
                    nonlocal seen_done_without_cb, seen_work_done_pending_fut
                    watchdog_handle = None
                    if aio_fut.done():
                        return
                    try:
                        fut_done = torch_fut.done()
                    except BaseException as exc:
                        aio_fut.set_exception(exc)
                        return
                    if fut_done:
                        if callback_invoked:
                            # Callback already fired and queued _resolve; resolve
                            # silently without emitting a false-positive warning.
                            _resolve(torch_fut)
                            return
                        if not seen_done_without_cb and _FUTURE_CALLBACK_CONFIRM_INTERVAL > 0:
                            # Release the GIL briefly in case the C++ thread just
                            # flipped done() and is waiting on the GIL to run _on_done.
                            seen_done_without_cb = True
                            watchdog_handle = loop.call_later(_FUTURE_CALLBACK_CONFIRM_INTERVAL, _watchdog)
                            return
                        logger.warning(
                            'wait_dist_work: torch future completed without invoking callback; recovering.'
                        )
                        _resolve(torch_fut)
                        return
                    try:
                        work_done = callable(is_completed) and is_completed()
                    except BaseException as exc:
                        aio_fut.set_exception(exc)
                        return
                    if work_done:
                        if not seen_work_done_pending_fut and _FUTURE_CALLBACK_CONFIRM_INTERVAL > 0:
                            seen_work_done_pending_fut = True
                            watchdog_handle = loop.call_later(_FUTURE_CALLBACK_CONFIRM_INTERVAL, _watchdog)
                            return
                        logger.warning(
                            'wait_dist_work: dist work is_completed() became True while future stayed pending; '
                            'recovering.'
                        )
                        aio_fut.set_result(None)
                        return
                    now = loop.time()
                    if _FUTURE_STALL_WARN_INTERVAL > 0 and now >= next_warn_at:
                        logger.warning(
                            'wait_dist_work: still waiting on dist work after %.1fs.',
                            now - wait_start,
                        )
                        next_warn_at = now + _FUTURE_STALL_WARN_INTERVAL
                    watchdog_handle = loop.call_later(_FUTURE_CALLBACK_CHECK_INTERVAL, _watchdog)

                add_cb(_on_done)
                if _FUTURE_CALLBACK_CHECK_INTERVAL > 0 and not aio_fut.done():
                    watchdog_handle = loop.call_later(_FUTURE_CALLBACK_CHECK_INTERVAL, _watchdog)
                try:
                    await aio_fut
                finally:
                    if watchdog_handle is not None:
                        watchdog_handle.cancel()
            else:
                while not torch_fut.done():
                    await asyncio.sleep(0)
        # ProcessGroupNCCL completes its future at enqueue time rather than op
        # completion; only skip polling once is_completed() confirms readiness.
        if not (callable(is_completed) and not is_completed()):
            work_wait = getattr(work, 'wait', None)
            if callable(work_wait):
                work_wait()
            elif callable(getattr(torch_fut, 'wait', None)):
                torch_fut.wait()
            return

    if not callable(is_completed):
        work.wait()
        return

    while not is_completed():
        await asyncio.sleep(timeout)
    work.wait()


class DistGatherScalar:
    """Distribute value gather."""

    def __init__(self, val, size: int, device: str = 'cpu', group: dist.ProcessGroup = None):
        self.val = val
        self.device = device
        self.group = group

        self.all_vals = torch.tensor([val] * size, device=device)
        self.worker = dist.all_gather_into_tensor(self.all_vals,
                                                  self.all_vals.new_tensor([val]),
                                                  group=group,
                                                  async_op=True)

    async def async_wait(self, timeout: float = 0.001):
        await wait_dist_work(self.worker, timeout=timeout)
        return self.all_vals


@dataclass
class DPForwardMeta:
    """Local scalar metadata to be gathered across DP ranks."""

    is_decoding: bool
    is_dummy: bool
    num_tokens: int
    is_sleeping: bool
    batch_size: int
    max_kv_seqlen: int
    draft_num_tokens: int | None = None
    enable_microbatch: bool | None = None
    block_query_ready: bool = False

    BASE_FIELDS: ClassVar[tuple[str, ...]] = (
        'is_decoding',
        'is_dummy',
        'num_tokens',
        'is_sleeping',
        'batch_size',
        'max_kv_seqlen',
    )
    SPEC_FIELDS: ClassVar[tuple[str, ...]] = (
        'draft_num_tokens',
    )
    BLOCK_FIELDS: ClassVar[tuple[str, ...]] = ('block_query_ready',)
    MICRO_BATCH_FIELDS: ClassVar[tuple[str, ...]] = ('enable_microbatch', )

    @classmethod
    def field_names(cls, *, is_spec_enabled: bool, is_microbatch_enabled: bool,
                    is_block_spec_enabled: bool = False) -> tuple[str, ...]:
        """Get the serialization schema for DP forward metadata."""
        field_names = cls.BASE_FIELDS
        if is_spec_enabled:
            field_names += cls.SPEC_FIELDS
        if is_block_spec_enabled:
            field_names += cls.BLOCK_FIELDS
        if is_microbatch_enabled:
            field_names += cls.MICRO_BATCH_FIELDS
        return field_names

    def values(self, *, is_spec_enabled: bool, is_microbatch_enabled: bool,
               is_block_spec_enabled: bool = False) -> list[int]:
        """Serialize local metadata for scalar all-gather."""
        raw_values = {
            'is_decoding': int(self.is_decoding),
            'is_dummy': int(self.is_dummy),
            'num_tokens': self.num_tokens,
            'is_sleeping': int(self.is_sleeping),
            'batch_size': self.batch_size,
            'max_kv_seqlen': self.max_kv_seqlen,
            'draft_num_tokens': self.draft_num_tokens if self.draft_num_tokens is not None else self.num_tokens,
            'enable_microbatch': int(self.enable_microbatch or False),
            'block_query_ready': int(self.block_query_ready),
        }
        return [
            raw_values[name]
            for name in self.field_names(
                is_spec_enabled=is_spec_enabled,
                is_microbatch_enabled=is_microbatch_enabled,
                is_block_spec_enabled=is_block_spec_enabled,
            )
        ]


@dataclass
class GatheredDPForwardMeta:
    """Named DP metadata after scalar all-gather."""

    is_decoding: torch.Tensor
    is_dummy: torch.Tensor
    num_tokens: torch.Tensor
    is_sleeping: torch.Tensor
    batch_size: torch.Tensor
    max_kv_seqlen: torch.Tensor
    draft_num_tokens: torch.Tensor | None = None
    enable_microbatch: torch.Tensor | None = None
    block_query_ready: torch.Tensor | None = None

    @classmethod
    def from_values(cls, values: torch.Tensor, *, is_spec_enabled: bool, is_microbatch_enabled: bool,
                    is_block_spec_enabled: bool = False):
        """Deserialize gathered scalar values into named tensors."""
        field_names = DPForwardMeta.field_names(
            is_spec_enabled=is_spec_enabled,
            is_microbatch_enabled=is_microbatch_enabled,
            is_block_spec_enabled=is_block_spec_enabled,
        )
        columns = dict(zip(field_names, values.unbind(dim=1)))
        return cls(**columns)

    @property
    def global_is_decoding(self):
        """Whether all DP ranks are decoding."""
        return self.is_decoding.all().item()

    @property
    def is_all_dummy(self):
        """Whether all DP ranks have dummy inputs."""
        return self.is_dummy.all().item()

    @property
    def is_all_sleeping(self):
        """Whether all DP ranks are sleeping."""
        return self.is_sleeping.all().item()

    @property
    def all_batch_sizes(self):
        """Batch size on each DP rank."""
        return self.batch_size.tolist()

    @property
    def all_num_tokens(self):
        """Main model token count on each DP rank."""
        return self.num_tokens.tolist()

    @property
    def all_draft_num_tokens(self):
        """Draft model token count on each DP rank."""
        assert self.draft_num_tokens is not None
        return self.draft_num_tokens.tolist()

    @property
    def global_enable_microbatch(self):
        """Whether all DP ranks enable microbatch for this forward."""
        assert self.enable_microbatch is not None
        return self.enable_microbatch.all().item()
