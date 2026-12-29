# Copyright (c) OpenMMLab. All rights reserved.
"""Consume routed experts from an LMDeploy response."""
import asyncio
import threading

import numpy as np

RoutedExperts = np.ndarray | list[list[list[int]]] | str | None
_store = None
_lookup_lock = threading.Lock()


def _lookup_store(session):
    import ray

    global _store
    with _lookup_lock:
        if _store is None or _store[0] != session:
            _store = session, ray.get_actor('shared_store', namespace='lmdeploy')
        return _store


async def _consume_key(key: str, *, discard: bool) -> np.ndarray | None:
    import ray

    global _store
    if not ray.is_initialized():
        raise RuntimeError('Connect to the same Ray cluster as the LMDeploy server before reading routed experts')
    ctx = ray.get_runtime_context()
    session = ctx.gcs_address, ctx.get_job_id()
    cached = _store
    if cached is None or cached[0] != session:
        lookup = asyncio.create_task(asyncio.to_thread(_lookup_store, session))
        try:
            cached = await asyncio.shield(lookup)
        except asyncio.CancelledError:
            # Cancellation before the first RPC would leave the key unclaimed.
            def release(done):
                if not done.cancelled() and done.exception() is None:
                    store = done.result()[1]
                    if hasattr(store, 'discard'):
                        store.discard.remote(key)
                    else:
                        store.get.remote(key)

            lookup.add_done_callback(release)
            raise
    store = cached[1]
    try:
        if discard and hasattr(store, 'discard'):
            await store.discard.remote(key)
            return None
        # Legacy get also consumes the key. Never switch protocols after a failed claim.
        if not hasattr(store, 'take_ref'):
            routes = await store.get.remote(key)
            return None if discard else np.asarray(routes)
        ref, rows = await store.take_ref.remote(key)
    except ray.exceptions.ActorDiedError:
        if _store is cached:
            _store = None
        raise

    if discard:
        return None
    # A producer failure after the claim does not invalidate the directory.
    routes = await ref
    if type(rows) is not int or not 0 <= rows <= len(routes):
        raise ValueError(f'Invalid routed expert row count: rows={rows}, available_rows={len(routes)}')
    return routes[:rows]


async def resolve_routed_experts(value: RoutedExperts) -> np.ndarray | None:
    """Return the routing array, possibly read-only, or None for absent data.

    String keys require a connection to the server's Ray cluster and can be claimed only once.
    """
    if value is None or isinstance(value, np.ndarray):
        return value
    if isinstance(value, list):
        return np.asarray(value)
    if isinstance(value, str):
        return await _consume_key(value, discard=False)
    raise TypeError(f'Unsupported routed experts type: {type(value).__name__}')


async def discard_routed_experts(value: RoutedExperts) -> None:
    """Release an unclaimed Ray key; inline or absent data is a no-op."""
    if isinstance(value, str):
        await _consume_key(value, discard=True)
