# Copyright (c) OpenMMLab. All rights reserved.
"""Admission and cross-rank metadata for online weight updates."""
import asyncio
import hashlib
import threading
from typing import NamedTuple

WeightUpdateState = tuple[bool, int, tuple[str, str | None] | None]


class WeightUpdateLock:
    """Serialize scheduler RPCs with synchronous wakeup and pre-start updates.

    A synchronous caller may run on the scheduling thread itself. Fail fast there and let coroutines wait without
    blocking that thread.
    """

    def __init__(self):
        self._lock = threading.Lock()

    def locked(self):
        return self._lock.locked()

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Another weight update or sleep operation is running.')
        return self

    def __exit__(self, *exc):
        self._lock.release()

    async def __aenter__(self):
        while not self._lock.acquire(blocking=False):
            await asyncio.sleep(0.005)
        return self

    async def __aexit__(self, *exc):
        self._lock.release()


def aggregate_weight_update_state(states: list[WeightUpdateState]) -> WeightUpdateState:
    """Any outstanding owner vetoes admission, even without parameter
    writes."""
    dirty, epochs, owners = zip(*states)
    return any(dirty), max(epochs), next((owner for owner in owners if owner is not None), None)


def validate_weight_update_dp(dist, sleeping: bool):
    """Exclude autonomous DP forwards before joining any receiver-side vote."""
    if not sleeping and getattr(dist, 'dp', 1) > 1:
        raise RuntimeError('Online weight updates with dp > 1 require sleep() so all DP ranks quiesce '
                           'before collective weight commit')


def validate_weight_update(cache, dist, sleeping: bool, *, connector_active: bool = False):
    """Reject unsafe updates before writing weights."""
    validate_weight_update_dp(dist, sleeping)
    transfer = getattr(cache, 'kv_transfer_config', None)
    store = (connector_active or getattr(cache, 'use_mooncake_store', False)
             or getattr(transfer, 'kv_connector', None) == 'MooncakeStoreConnector')
    options = getattr(transfer, 'kv_connector_extra_config', None) or {}
    if store and not options.get('rl_weight_versioning', False):
        raise RuntimeError('Online weight updates with MooncakeStoreConnector require rl_weight_versioning=True '
                           '(and sleep) so updated weights cannot read stale remote KV')
    if store and not sleeping:
        raise RuntimeError('RL Mooncake Store weight updates require sleep before updating weights')


def metadata_digest(metadata):
    """Hash ordered, host-only protocol metadata."""
    return hashlib.sha256(repr(metadata).encode()).digest()


class WeightManifest:
    """Cache a per-role key vote across the load, finalize and graph votes."""

    def __init__(self):
        self.keys = []
        self.local_keys = []
        self._digest = None

    def extend(self, model, weights):
        normalize = getattr(model, 'local_weight_update_key', None)
        self._digest = None
        for name, tensor in weights:
            dtype_name = str(getattr(tensor, 'dtype', ''))
            self.keys.append((name, dtype_name))
            local_name = normalize(name) if normalize else name
            self.local_keys.append(None if local_name is None else (local_name, dtype_name))

    def digest(self):
        if not self.keys:
            return None
        if self._digest is None:
            # Sorting preserves duplicate count and tolerates different IPC
            # bucket boundaries. Foreign EP keys require identical HF streams.
            canonical = metadata_digest(sorted(self.keys))
            if None in self.local_keys:
                local = None
            elif self.local_keys == self.keys:
                local = canonical
            else:
                local = metadata_digest(sorted(self.local_keys))
            self._digest = (len(self.keys), canonical, local)
        return self._digest

    @staticmethod
    def agree(digests):
        if len(set(digests)) <= 1:
            return True
        if None in digests:
            return False
        counts, canonical, local = zip(*digests)
        return len(set(counts)) == 1 and (
            len(set(canonical)) == 1 or (None not in local and len(set(local)) == 1))


class WeightUpdateRejected(NamedTuple):
    """A normal (success, message) response with proof that no write
    started."""
    success: bool
    message: str


def reduce_worker_status(results, op_name):
    """Aggregate per-worker boolean status and error messages across ranks."""
    successes, messages = zip(*results)
    if all(successes):
        if all(isinstance(result, WeightUpdateRejected) for result in results):
            return WeightUpdateRejected(True, messages[0])
        return True, messages[0]
    message = ' | '.join(f'rank{idx}: {message}' for idx, message in enumerate(messages))
    message = f'{op_name}: {message}'
    # A single writer (or a legacy worker without a proof) invalidates the
    # old model even when another rank rejected before loading its bucket.
    if all(isinstance(result, WeightUpdateRejected) for result in results):
        return WeightUpdateRejected(False, message)
    return False, message
