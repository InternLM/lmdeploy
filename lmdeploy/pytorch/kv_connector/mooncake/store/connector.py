# Copyright (c) OpenMMLab. All rights reserved.
"""Role adapter for the Mooncake Store scheduler and worker components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from lmdeploy.pytorch.kv_connector.base import (
    KVCachePool,
    KVCacheValue,
    KVConnectorBase,
    KVConnectorOutput,
    KVConnectorResult,
    KVConnectorRole,
    KVConnectorStepInput,
    RequestId,
)

from .data import MooncakeStoreConnectorMetadata, validate_kv_head_replica_num
from .scheduler import MooncakeStoreScheduler
from .worker import MooncakeStoreWorker, StoreSession

if TYPE_CHECKING:
    import torch

    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.messages import SchedulerSequence
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager
    from lmdeploy.pytorch.prefix_cache_state import StorePrefix


class MooncakeStoreConnector(KVConnectorBase):
    """Delegate connector calls to the component for this process role."""

    def __init__(
        self,
        role: KVConnectorRole,
        cache_config: CacheConfig,
        *,
        global_rank: int = 0,
        tp_rank: int = 0,
        tp_size: int = 1,
        kv_head_replica_num: int = 1,
        store_session: StoreSession | None = None,
    ) -> None:
        super().__init__(role)

        kv_transfer_config = cache_config.kv_transfer_config
        if kv_transfer_config is None or not kv_transfer_config.is_kv_transfer_instance:
            raise ValueError('MooncakeStoreConnector requires an enabled kv_transfer_config')
        if kv_transfer_config.kv_connector != 'MooncakeStoreConnector':
            raise ValueError(
                f'MooncakeStoreConnector cannot use kv_connector={kv_transfer_config.kv_connector!r}')
        validate_kv_head_replica_num(kv_head_replica_num, tp_size)

        self.kv_role = kv_transfer_config.kv_role

        self.connector_scheduler: MooncakeStoreScheduler | None = None
        self.connector_worker: MooncakeStoreWorker | None = None
        if role is KVConnectorRole.SCHEDULER:
            self.connector_scheduler = MooncakeStoreScheduler(cache_config)
        else:
            self.connector_worker = MooncakeStoreWorker(
                cache_config,
                global_rank=global_rank,
                tp_rank=tp_rank,
                tp_size=tp_size,
                kv_head_replica_num=kv_head_replica_num,
                session=store_session,
            )

    def _require_scheduler(self) -> MooncakeStoreScheduler:
        scheduler = self.connector_scheduler
        if scheduler is None:
            raise RuntimeError('scheduler-side method called on a worker MooncakeStoreConnector')
        return scheduler

    def _require_worker(self) -> MooncakeStoreWorker:
        worker = self.connector_worker
        if worker is None:
            raise RuntimeError('worker-side method called on a scheduler MooncakeStoreConnector')
        return worker

    # Scheduler-side methods.

    def prefetch_lookups(self, requests: Sequence[SchedulerSequence]) -> None:
        self._require_scheduler().prefetch_lookups(requests)

    def bind_compact_state_manager(self, owner: SSMStateManager) -> None:
        self._require_scheduler().bind_compact_state_manager(owner)

    def get_num_new_matched_tokens(
        self,
        request: SchedulerSequence,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        return self._require_scheduler().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(
        self,
        request: SchedulerSequence,
        block_ids: Sequence[int],
        num_external_tokens: int,
    ) -> None:
        return self._require_scheduler().update_state_after_alloc(request, block_ids, num_external_tokens)

    def build_connector_meta(
        self,
        step_input: KVConnectorStepInput,
    ) -> MooncakeStoreConnectorMetadata | None:
        return self._require_scheduler().build_connector_meta(step_input)

    def can_split_for_interval_save(self, seq: SchedulerSequence) -> bool:
        return self._require_scheduler().can_split_for_interval_save(seq)

    def plan_compact_save_steps(self, running, token_lens, checkpoint_steps, *, skipped=None):
        return self._require_scheduler().plan_compact_save_steps(running, token_lens, checkpoint_steps, skipped=skipped)

    def record_compact_save_skips(self, skipped):
        self._require_scheduler().record_compact_save_skips(skipped)

    def rollback_compact_metadata(self, metadata):
        self._require_scheduler().rollback_compact_metadata(metadata)

    def on_new_request(self, request: SchedulerSequence) -> None:
        return self._require_scheduler().on_new_request(request)

    def reserve_decode_snapshot(self, request: SchedulerSequence) -> int:
        return self._require_scheduler().reserve_decode_snapshot(request)

    def release_decode_snapshot(self, slot: int) -> None:
        self._require_scheduler().release_decode_snapshot(slot)

    def get_store_prefix(self, request: SchedulerSequence) -> StorePrefix:
        return self._require_scheduler().get_store_prefix(request)

    def queue_decode_save(self, step_input: KVConnectorStepInput) -> MooncakeStoreConnectorMetadata | None:
        return self._require_scheduler().queue_decode_save(step_input)

    def is_lookup_pending(self, request_id: RequestId) -> bool:
        return self._require_scheduler().is_lookup_pending(request_id)

    def cancel_lookup(self, request_id: RequestId) -> None:
        return self._require_scheduler().cancel_lookup(request_id)

    def reject_load_result(self, request_id: RequestId) -> None:
        self._require_scheduler().reject_load_result(request_id)

    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> KVConnectorResult:
        return self._require_scheduler().update_connector_output(connector_output)

    def finish_transfers_after_worker_drain(self) -> None:
        return self._require_scheduler().finish_transfers_after_worker_drain()

    def request_finished(
        self,
        request: SchedulerSequence,
    ) -> None:
        return self._require_scheduler().request_finished(request)

    # Worker-side methods.

    def register_kv_caches(
        self,
        kv_caches: Mapping[str, KVCacheValue],
        *,
        state_cache_pools: Sequence[KVCachePool] = (),
        cache_schema: str = '',
        state_cache_schema: str | None = None,
        routed_experts_cache: torch.Tensor | None = None,
    ) -> None:
        return self._require_worker().register_kv_caches(
            kv_caches,
            state_cache_pools=state_cache_pools,
            cache_schema=cache_schema,
            **({'state_cache_schema': state_cache_schema} if state_cache_schema is not None else {}),
            **({'routed_experts_cache': routed_experts_cache} if routed_experts_cache is not None else {}),
        )

    def start_load_kv(self) -> None:
        connector_metadata = self._get_connector_metadata()
        return self._require_worker().start_load_kv(connector_metadata)

    def start_save_kv(self) -> None:
        connector_metadata = self._get_connector_metadata()
        return self._require_worker().start_save_kv(connector_metadata)

    def get_finished(self) -> KVConnectorOutput:
        return self._require_worker().get_finished()

    def suspend(self) -> StoreSession | None:
        return self._require_worker().suspend()

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.shutdown()
        return self._require_worker().shutdown()
