# Copyright (c) OpenMMLab. All rights reserved.
"""Paging ownership of PD exports and receives; callbacks never own memory."""
import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from time import monotonic, perf_counter, time
from uuid import uuid4

import numpy as np

from lmdeploy.logger import get_logger
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.disagg.config import PD_RELEASE_TIMEOUT, PD_TRANSFER_TIMEOUT
from lmdeploy.pytorch.disagg.conn.protocol import PDControlRequest, PDHandoff
from lmdeploy.pytorch.disagg.messages import PDReceiveRequest
from lmdeploy.pytorch.messages import UpdateTokenMode

from .compact_state import SSMStateManager, StateAccess

logger = get_logger('lmdeploy')


def prompt_digest(seq, tokens) -> str:
    """Bind a handoff to tokens, adapter, media identities and continuation
    positions."""
    delta = (int(seq.history_mrope_pos_ids[len(tokens) - 1].max()) + 1 - len(tokens)
             if seq._seq_meta.use_mrope else None)
    identity = (seq.adapter_name, seq.get_prefix_cache_multimodal_identity(0, len(tokens)), delta)
    digest = hashlib.sha256(np.asarray(tokens, dtype='<i8').tobytes())
    digest.update(json.dumps(identity, default=str, sort_keys=True).encode())
    return digest.hexdigest()


@dataclass
class PDExport:
    """Track cache holds and the receiver grant for one published handoff."""

    sequence: object
    handoff: PDHandoff
    logical_blocks: np.ndarray
    state_access: StateAccess | None
    receiver_epoch: str = ''
    receiver_seq_id: int | None = None
    receiver_engine_id: str = ''
    revoked: bool = False
    published_at: float = field(default_factory=monotonic)
    renewed_at: float = field(default_factory=monotonic)
    reason: str = ''


@dataclass
class PDReceive:
    """Own one remote lease, then its admitted destinations until I/O drains.

    logical_blocks=None means no Decode resources have been allocated. The same record survives admission so
    cancellation cannot lose an in-flight claim.
    """

    sequence: object
    request: PDReceiveRequest
    logical_blocks: np.ndarray | None = None
    state_access: StateAccess | None = None
    queued_at: float = field(default_factory=monotonic)
    admitted_at: float | None = None
    lease_deadline: float = 0.0
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    external_tokens: int = 0
    cancelled: str = ''
    failed_at: float | None = None
    error: str = ''

    @property
    def quarantined(self):
        """Whether a failed receive is held pending proof of drain."""
        return self.failed_at is not None


class PDCoordinator:
    """Serialize grants/cancellation on the scheduler loop and pin allocations.

    Receivers renew source leases until native I/O drains, including after cancellation. Source expiry bounds abandoned
    grants. Destination reuse requires proof of drain.
    """

    def __init__(self, block_manager, state_manager, metrics=None):
        self.metrics = metrics
        self.block_manager = block_manager
        self.state_manager = state_manager
        self.epoch = uuid4().hex
        self.exports: dict[str, PDExport] = {}
        # Coalesce source releases for the scheduler's pressure wait. The
        # caller ends the returned sequence synchronously before yielding.
        self.exports_released = asyncio.Event()
        self._export_by_sequence = {}
        self.receives: dict[int, PDReceive] = {}
        self.release_timeout = PD_RELEASE_TIMEOUT
        self.transfer_timeout = PD_TRANSFER_TIMEOUT
        self.max_pending_receives = envs.pd_max_pending_receives
        self.queue_timeout = envs.pd_queue_timeout
        if self.max_pending_receives <= 0 or not 0 < self.queue_timeout < float('inf'):
            raise ValueError('PD pending receive limit and queue timeout must be positive and finite.')
        self.forced_releases = 0
        # External prefix statistics include P-to-D tokens not already present in D's local prefix.
        self.external_prefix_cache_queries = 0
        self.external_prefix_cache_hits = 0
        self.notifications: list[tuple[str, PDControlRequest]] = []

    def validate_receive(self, seq, cache_schema, *, attn_tp=1):
        """Reject handoffs that mismatch the prompt or execution schema."""
        handoff = seq.migration_request.handoff
        handoff.validate_state_layout(attn_tp, compact=isinstance(self.state_manager, SSMStateManager))
        if (handoff.cache_schema != cache_schema or handoff.block_size != seq.block_size
                or handoff.prompt_token_count != seq.num_valid_ids
                or (handoff.mrope_position_delta is not None) != seq._seq_meta.use_mrope
                or handoff.prompt_digest != prompt_digest(seq, seq.valid_ids)):
            raise ValueError('PD handoff does not match this prompt or execution schema.')

    def prepare_receive(self, seq):
        """Pin the matched prefix and private destinations before granting
        I/O."""
        receive = self.receives[seq.seq_id]
        migration = seq.migration_request
        handoff = migration.handoff
        matched = seq.num_history_ids // seq.block_size
        local_cached_tokens = min(handoff.valid_token_count, matched * seq.block_size)
        external_tokens = handoff.valid_token_count - local_cached_tokens
        local = self.block_manager.get_block_table(seq)
        pairs = list(zip(handoff.block_ids[matched:], local[matched:len(handoff.block_ids)].tolist()))
        if len(pairs) != len(handoff.block_ids) - matched and handoff.block_ids:
            raise ValueError('PD receiver has insufficient private block destinations.')
        access = None
        state_id = auxiliary_id = legacy_id = None
        if handoff.valid_token_count and seq.logical_state >= 0:
            if isinstance(self.state_manager, SSMStateManager):
                bank = self.state_manager.bank_for(seq)
                access = self.state_manager.submit_load(bank, handoff.valid_token_count)
                state_id, auxiliary_id = bank.unit_ids[0], bank.auxiliary_id
            else:
                legacy_id = seq.logical_state
                self.state_manager.retain_state(legacy_id)
        request = receive.request
        request.block_pairs = pairs
        request.state_id, request.auxiliary_id, request.legacy_state_id = state_id, auxiliary_id, legacy_id
        request.deadline = time() + self.transfer_timeout
        blocks = seq.logical_blocks.get_real_blocks().copy()
        self.block_manager.pin_logical_blocks(blocks)
        receive.logical_blocks, receive.state_access = blocks, access
        receive.external_tokens = external_tokens
        if self.metrics:
            receive.admitted_at = monotonic()
        receive.changed.set()
        # Count the eligible external span at admission; only completed receives count as hits.
        self.external_prefix_cache_queries += external_tokens
        logger.info('PD receive admitted: transfer_id=%s session_id=%s seq_id=%s remote_engine_id=%s '
                    'queue_wait_s=%.3f prompt_tokens=%s local_tokens=%s external_tokens=%s block_count=%s',
                    handoff.transfer_id, seq.session_id, seq.seq_id, migration.remote_engine_id,
                    max(0.0, perf_counter() - seq.arrive_time), handoff.valid_token_count,
                    local_cached_tokens, external_tokens, len(pairs))

    def enqueue_receive(self, seq):
        """Reserve a bounded remote lease slot without allocating Decode KV."""
        if len(self.receives) >= self.max_pending_receives:
            raise ValueError(f'PD pending receive limit ({self.max_pending_receives}) exceeded.')
        if seq.seq_id in self.receives:
            raise ValueError('Sequence already has a pending PD receive.')
        migration = seq.migration_request
        request = PDReceiveRequest(remote_engine_id=migration.remote_engine_id, handoff=migration.handoff,
                                   block_pairs=[])
        self.receives[seq.seq_id] = PDReceive(seq, request)

    def can_admit_receive(self, seq):
        """Only a live, acknowledged lease may acquire destination
        resources."""
        receive = self.receives.get(seq.seq_id)
        now = monotonic()
        return (receive is not None and not receive.quarantined and receive.logical_blocks is None
                and now < receive.lease_deadline and now < receive.queued_at + self.queue_timeout)

    def finish_receive(self, seq, result) -> str:
        """A late completion may release its own hold, but never a newer
        receive."""
        receive = self.receives.get(seq.seq_id)
        if receive is None or result.transfer_id != receive.request.handoff.transfer_id:
            return 'stale'
        if result.status not in ('completed', 'failed_drained'):
            self.quarantine_receive(seq, result.error or 'PD native completion is unknown.', 'completion_unknown')
            return 'quarantined'
        success = (result.status == 'completed' and receive.logical_blocks is not None
                   and not receive.cancelled and not receive.quarantined)
        self._release_receive(receive, success=success)
        if self.metrics and not receive.quarantined:
            self.metrics.inc('pd_receives_total', outcome='success' if success else 'error')
            if not success:
                self.metrics.inc('pd_failures_total', reason='transfer')
        if success:
            self.external_prefix_cache_hits += receive.external_tokens
            handoff = receive.request.handoff
            seq.set_step(handoff.valid_token_count)
            seq.update_token_ids(np.array([handoff.first_token_id], dtype=np.int64),
                                 draft_token_ids=np.asarray(handoff.draft_token_ids, dtype=np.int64),
                                 mode=UpdateTokenMode.PREFILL, model_meta=handoff.model_meta)
            seq.sampling_param.random_seed = handoff.random_seed
            seq.remote_prefill_cached_tokens = handoff.prefill_cached_tokens
            seq.pd_decode_pending = True
            if self.metrics and receive.admitted_at is not None:
                seq.pd_ready_at = monotonic()
                self.metrics.observe('pd_receive_stage_seconds', receive.admitted_at - receive.queued_at, stage='queue')
                self.metrics.observe('pd_receive_stage_seconds', seq.pd_ready_at - receive.admitted_at, stage='receive')
                self.metrics.inc('pd_receive_tokens_total', receive.external_tokens, source='remote')
                self.metrics.inc('pd_receive_tokens_total', handoff.valid_token_count - receive.external_tokens,
                                 source='local')
            seq.migration_request = None
            seq.kv_token_limit = None
            return 'ready'
        return receive.cancelled or 'error'

    def quarantine_receive(self, seq, reason, category='control'):
        """Record the first receive failure while retaining its cache holds."""
        receive = self.receives[seq.seq_id]
        if receive.failed_at is None:
            receive.failed_at = monotonic()
            receive.error = reason
            if self.metrics:
                # A later proof of drain releases ownership but cannot change the terminal outcome.
                self.metrics.inc('pd_receives_total', outcome='cancel' if receive.cancelled else 'error')
                if not receive.cancelled:
                    self.metrics.inc('pd_failures_total', reason=category)
            receive.changed.set()

    def _release_receive(self, receive, *, success):
        """Finalize the state load and release this receive's cache holds."""
        if receive.state_access is not None:
            self.state_manager.complete(receive.state_access, success=success)
        elif receive.request.legacy_state_id is not None:
            self.state_manager.free_state(receive.request.legacy_state_id)
        if receive.logical_blocks is not None:
            self.block_manager.release_logical_blocks(receive.logical_blocks)
        del self.receives[receive.sequence.seq_id]

    def publish(self, seq, cache_schema, state_ids, *, attn_tp=1,
                draft_token_ids=(), first_token_logprobs=None) -> PDHandoff:
        """Pin the completed prompt cache and publish its decode handoff.

        Repeated calls for the same sequence return its existing handoff without acquiring additional holds. Compact
        state IDs must belong to the frozen request bank.
        """
        existing = self._export_by_sequence.get(seq.seq_id)
        if existing is not None:
            return self.exports[existing].handoff
        tokens = seq.pd_prompt_tokens
        boundary = len(tokens)
        count = (boundary + seq.block_size - 1) // seq.block_size
        blocks = seq.logical_blocks.get_real_blocks()[:count].copy()
        physical = self.block_manager.resolve_gpu_block_offsets(blocks).tolist()
        compact = isinstance(self.state_manager, SSMStateManager)
        auxiliary = seq.logical_state if compact and boundary else None
        legacy = seq.logical_state if not compact and seq.logical_state >= 0 and boundary else None
        handoff = PDHandoff(transfer_id=uuid4().hex, engine_epoch=self.epoch, session_id=seq.session_id,
                            cache_schema=cache_schema,
                            prompt_digest=prompt_digest(seq, tokens), prompt_token_count=len(tokens),
                            prefill_cached_tokens=seq.cached_tokens,
                            valid_token_count=boundary, block_size=seq.block_size, block_ids=physical,
                            first_token_id=int(seq.generated_ids[0]), draft_token_ids=list(draft_token_ids),
                            random_seed=seq.sampling_param.random_seed, random_offset=seq.num_valid_ids,
                            first_token_logprobs=first_token_logprobs, model_meta=seq.model_meta,
                            multimodal_spans=list(seq.get_prefix_cache_multimodal_identity(0, boundary)),
                            mrope_position_delta=(int(seq.history_mrope_pos_ids[boundary - 1].max()) + 1 - boundary
                                                  if seq._seq_meta.use_mrope else None),
                            state_ids=state_ids if compact and boundary else [], auxiliary_id=auxiliary,
                            legacy_state_id=legacy)
        handoff.validate_state_layout(attn_tp, compact=compact)
        access = None
        if auxiliary is not None:
            bank = self.state_manager.bank_for(seq)
            access = self.state_manager.submit_export(bank)
            valid_ids = set(bank.unit_ids)
            if bank.input_ref is not None:
                valid_ids.add(bank.input_ref.unit_id)
            if not set(state_ids).issubset(valid_ids):
                self.state_manager.complete(access)
                raise ValueError('Worker export state is not owned by the frozen request bank.')
        elif legacy is not None:
            self.state_manager.retain_state(legacy)
        self.block_manager.pin_logical_blocks(blocks)
        self.exports[handoff.transfer_id] = PDExport(seq, handoff, blocks, access)
        self._export_by_sequence[seq.seq_id] = handoff.transfer_id
        if self.metrics:
            self.metrics.inc('pd_exports_published_total')
        logger.info('PD export published: transfer_id=%s session_id=%s seq_id=%s engine_epoch=%s '
                    'prompt_tokens=%s block_count=%s', handoff.transfer_id, seq.session_id, seq.seq_id,
                    self.epoch, handoff.valid_token_count, len(blocks))
        return handoff

    def control(self, request: PDControlRequest):
        if not self.metrics:
            return self._control(request)
        try:
            result = self._control(request)
        except ValueError:
            self.metrics.inc('pd_control_total', action=request.action, result='rejected')
            raise
        self.metrics.inc('pd_control_total', action=request.action, result='processed')
        return result

    def _control(self, request: PDControlRequest):
        """Return the released sequence, or None while its resources stay
        held."""
        if request.action == 'abort':
            if request.receiver_epoch != self.epoch:
                raise ValueError('PD receiver incarnation has changed.')
            for receive in self.receives.values():
                handoff = receive.request.handoff
                if (handoff.transfer_id == request.transfer_id and handoff.engine_epoch == request.engine_epoch
                        and (request.receiver_seq_id is None or receive.sequence.seq_id == request.receiver_seq_id)):
                    self.quarantine_receive(receive.sequence, request.reason or 'Prefill abandoned this transfer.')
                    break
            return None
        if request.engine_epoch != self.epoch:
            logger.error('PD control rejected: action=%s transfer_id=%s reason=engine_epoch_mismatch '
                         'request_engine_epoch=%s local_engine_epoch=%s receiver_engine_id=%s '
                         'receiver_epoch=%s', request.action, request.transfer_id, request.engine_epoch,
                         self.epoch, request.receiver_engine_id, request.receiver_epoch)
            raise ValueError('PD engine incarnation has changed.')
        export = self.exports.get(request.transfer_id)
        if export is None:
            if request.action in ('claim', 'renew'):
                logger.error('PD grant rejected: transfer_id=%s reason=export_not_found '
                             'request_engine_epoch=%s local_engine_epoch=%s receiver_engine_id=%s '
                             'receiver_epoch=%s', request.transfer_id, request.engine_epoch, self.epoch,
                             request.receiver_engine_id, request.receiver_epoch)
                raise ValueError('PD export is no longer available.')
            return None
        same_reader = (export.receiver_epoch == request.receiver_epoch
                       and export.receiver_seq_id == request.receiver_seq_id)
        if request.action == 'renew':
            if not export.receiver_epoch or not same_reader:
                raise ValueError('Only the granted receiver can renew a PD export.')
            now = monotonic()
            if now - export.renewed_at >= self.release_timeout:
                raise ValueError('PD source lease expired before renewal.')
            # A revoked request can still own submitted DMA. Renewal grants no new reader.
            export.renewed_at = now
            return None
        if request.action == 'claim':
            if not request.receiver_epoch or export.revoked:
                logger.error('PD claim rejected: transfer_id=%s reason=%s revoked=%s revoke_reason=%s '
                             'receiver_engine_id=%s receiver_epoch=%s', request.transfer_id,
                             'receiver_epoch_missing' if not request.receiver_epoch else 'export_revoked',
                             export.revoked, export.reason, request.receiver_engine_id,
                             request.receiver_epoch)
                raise ValueError(export.reason or 'PD export was revoked or has no receiver incarnation.')
            if export.receiver_epoch and not same_reader:
                logger.error('PD claim rejected: transfer_id=%s reason=already_claimed '
                             'claimed_receiver_engine_id=%s claimed_receiver_epoch=%s '
                             'request_receiver_engine_id=%s request_receiver_epoch=%s '
                             'claimed_seq_id=%s request_seq_id=%s', request.transfer_id,
                             export.receiver_engine_id, export.receiver_epoch,
                             request.receiver_engine_id, request.receiver_epoch,
                             export.receiver_seq_id, request.receiver_seq_id)
                raise ValueError('PD export is already claimed by another receiver.')
            now = monotonic()
            if now - export.renewed_at >= self.release_timeout:
                raise ValueError('PD source lease expired before claim.')
            idle_before_renewal = max(0.0, now - export.renewed_at)
            initial_claim = not export.receiver_epoch
            export.receiver_epoch = request.receiver_epoch
            export.receiver_seq_id = request.receiver_seq_id
            export.receiver_engine_id = request.receiver_engine_id
            export.renewed_at = now
            if initial_claim:
                if self.metrics:
                    self.metrics.observe('pd_export_claim_seconds', now - export.published_at)
                logger.info('PD export claimed: transfer_id=%s session_id=%s seq_id=%s '
                            'receiver_engine_id=%s receiver_epoch=%s age_s=%.3f',
                            request.transfer_id, export.sequence.session_id, export.sequence.seq_id,
                            request.receiver_engine_id, request.receiver_epoch,
                            max(0.0, now - export.published_at))
            else:
                logger.debug('PD export lease renewed: transfer_id=%s receiver_engine_id=%s '
                             'receiver_epoch=%s idle_before_renewal_s=%.3f', request.transfer_id,
                             request.receiver_engine_id, request.receiver_epoch,
                             idle_before_renewal)
            return None
        if request.action in ('revoke', 'revoke_unclaimed'):
            # A rejected receive owns no grant. Check on P, atomically with claim,
            # so its cleanup cannot cancel a reader on another Decode instance.
            if request.action == 'revoke_unclaimed' and export.receiver_epoch:
                return None
            if request.receiver_epoch and export.receiver_epoch and not same_reader:
                raise ValueError('Only the granted receiver can revoke its PD read.')
            if not export.revoked:
                export.revoked = True
                export.reason = request.reason or 'Prefill request was cancelled.'
                logger.info('PD export revoked: transfer_id=%s session_id=%s seq_id=%s '
                            'receiver_engine_id=%s receiver_epoch=%s reason=%s',
                            request.transfer_id, export.sequence.session_id, export.sequence.seq_id,
                            export.receiver_engine_id, export.receiver_epoch, export.reason)
                if export.receiver_engine_id:
                    self.notifications.append((export.receiver_engine_id, PDControlRequest(
                        action='abort', transfer_id=request.transfer_id, engine_epoch=self.epoch,
                        receiver_epoch=export.receiver_epoch, receiver_seq_id=export.receiver_seq_id,
                        reason=export.reason)))
            if export.receiver_epoch:
                return None
            return self._release_export(export, reason='unclaimed_revoke')
        elif not export.receiver_epoch or not same_reader:
            logger.error('PD control rejected: action=%s transfer_id=%s reason=receiver_mismatch '
                         'claimed_receiver_engine_id=%s claimed_receiver_epoch=%s '
                         'request_receiver_engine_id=%s request_receiver_epoch=%s', request.action,
                         request.transfer_id, export.receiver_engine_id, export.receiver_epoch,
                         request.receiver_engine_id, request.receiver_epoch)
            raise ValueError('Only the granted receiver can release a PD export.')
        return self._release_export(export, reason='receiver_release')

    def holds(self, seq) -> bool:
        """Whether an export or receive holds this sequence's cache
        resources."""
        return seq.seq_id in self._export_by_sequence or seq.seq_id in self.receives

    def defer_end(self, seq, *, stop=False) -> bool:
        """Cancel a published request without making its memory evictable."""
        receive = self.receives.get(seq.seq_id)
        if receive is not None:
            if receive.cancelled != 'end':
                receive.cancelled = 'stop' if stop else 'end'
            self.quarantine_receive(seq, 'Decode request was cancelled.')
            return True
        transfer_id = self._export_by_sequence.get(seq.seq_id)
        if transfer_id is None:
            return False
        export = self.exports[transfer_id]
        self.control(PDControlRequest(action='revoke', transfer_id=transfer_id, engine_epoch=self.epoch))
        return bool(export.receiver_epoch)

    def has_pending(self) -> bool:
        """Whether any export or receive still owns cache holds."""
        return bool(self.exports or self.receives)

    def expire_exports(self, now: float) -> list:
        """Reclaim sources after 300 seconds without renewal, even after
        cancellation.

        This availability fallback cannot prove remote DMA has drained.
        """
        expired = [export for export in self.exports.values()
                   if now - export.renewed_at >= self.release_timeout]
        self.forced_releases += sum(bool(export.receiver_epoch) for export in expired)
        return [self._release_export(
            export,
            reason='receiver_lease_expired' if export.receiver_epoch else 'unclaimed_timeout',
        ) for export in expired]

    def require_drained(self):
        """Reject cache teardown while exports or receives still hold
        resources."""
        if self.has_pending():
            raise RuntimeError('PD cache is still owned by exports or receives; refusing cache release.')

    def reset(self):
        """Start a new engine incarnation after all PD cache holds are
        released."""
        self.require_drained()
        self.epoch = uuid4().hex
        self.notifications.clear()

    def record_metrics(self):
        """Expose gauges without changing ownership or renewing any lease."""
        m = self.metrics
        if not m:
            return
        now = monotonic()
        snapshot = self.snapshot()
        # Counter families strip _total in OpenMetrics. Keep the gauge distinct
        # from the pd_receives_total counter even when both are present.
        m.set('pd_receives_inflight', snapshot['receives'])
        for key in ('exports', 'grants', 'quarantined', 'oldest_quarantine_seconds'):
            m.set('pd_' + key, snapshot[key])
        m.set('pd_pinned_block_refs', snapshot['pinned_blocks'])
        m.counter('pd_forced_releases_total', self.forced_releases)
        m.set('pd_oldest_export_seconds', max((now - x.published_at for x in self.exports.values()), default=0))
        queued, receiving = 0., 0.
        for r in self.receives.values():
            if not r.quarantined:
                if r.admitted_at is None:
                    queued = max(queued, now - r.queued_at)
                else:
                    receiving = max(receiving, now - r.admitted_at)
        m.set('pd_oldest_queued_seconds', queued)
        m.set('pd_oldest_receiving_seconds', receiving)

    def record_transfer(self, result, elapsed):
        if not self.metrics:
            return
        m = self.metrics
        m.inc('mooncake_pd_transfers_total', status=result.status)
        if result.status == 'completed':
            if not result.transfer_segments:
                m.inc('mooncake_pd_empty_plans_total')
                return
            m.observe('mooncake_pd_plan_seconds', result.plan_seconds)
            m.observe('mooncake_pd_transfer_seconds', elapsed)
            m.observe('mooncake_pd_transfer_bytes', result.transfer_bytes)
            m.observe('mooncake_pd_transfer_segments', result.transfer_segments)

    def snapshot(self):
        """Report PD holds, quarantine age in seconds and forced releases."""
        now = monotonic()
        failures = [r.failed_at for r in self.receives.values() if r.quarantined]
        return dict(exports=len(self.exports), grants=sum(bool(x.receiver_epoch) for x in self.exports.values()),
                    receives=len(self.receives), queued_receives=sum(r.logical_blocks is None
                                                                   for r in self.receives.values()),
                    quarantined=len(failures),
                    oldest_quarantine_seconds=now - min(failures) if failures else 0.0,
                    forced_releases=self.forced_releases,
                    pinned_blocks=sum(len(x.logical_blocks) for x in (*self.exports.values(), *self.receives.values())
                                      if x.logical_blocks is not None))

    def _release_export(self, export, *, reason):
        """Release this export's cache holds and return its sequence."""
        self.block_manager.release_logical_blocks(export.logical_blocks)
        if export.state_access is not None:
            self.state_manager.complete(export.state_access)
        elif export.handoff.legacy_state_id is not None:
            self.state_manager.free_state(export.handoff.legacy_state_id)
        del self.exports[export.handoff.transfer_id]
        del self._export_by_sequence[export.sequence.seq_id]
        self.exports_released.set()
        now = monotonic()
        if self.metrics:
            self.metrics.inc('pd_exports_released_total', reason=reason)
            self.metrics.observe('pd_export_hold_seconds', now - export.published_at)
        log = logger.warning if reason in ('unclaimed_timeout', 'receiver_lease_expired') else logger.info
        log('PD export removed: transfer_id=%s session_id=%s seq_id=%s engine_epoch=%s '
            'reason=%s age_s=%.3f idle_s=%.3f receiver_engine_id=%s receiver_epoch=%s '
            'revoked=%s revoke_reason=%s block_count=%s',
            export.handoff.transfer_id, export.sequence.session_id, export.sequence.seq_id, self.epoch,
            reason, max(0.0, now - export.published_at), max(0.0, now - export.renewed_at),
            export.receiver_engine_id, export.receiver_epoch, export.revoked, export.reason,
            len(export.logical_blocks))
        return export.sequence
