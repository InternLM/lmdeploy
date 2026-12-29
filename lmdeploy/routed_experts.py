# Copyright (c) OpenMMLab. All rights reserved.
"""Consume routed experts from an LMDeploy response."""
import asyncio
import base64
import math
import threading

import numpy as np

from .messages import EncodedRoutedExperts, RoutedExpertsPayload

RoutedExperts = np.ndarray | RoutedExpertsPayload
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
    if isinstance(value, dict):
        return _decode_routed_experts(value)
    if isinstance(value, list):
        return np.asarray(value)
    if isinstance(value, str):
        return await _consume_key(value, discard=False)
    raise TypeError(f'Unsupported routed experts type: {type(value).__name__}')


async def discard_routed_experts(value: RoutedExperts) -> None:
    """Release an unclaimed Ray key; inline or absent data is a no-op."""
    if isinstance(value, str):
        await _consume_key(value, discard=True)


def encode_routed_experts(routes: np.ndarray) -> EncodedRoutedExperts:
    """Encode a sliced routing tensor without expanding it to Python
    integers."""
    if routes.ndim != 3 or routes.dtype.type is not np.uint16:
        raise ValueError('Expected uint16 routed experts with shape [tokens, layers, top_k]')
    data = np.ascontiguousarray(routes, dtype='<u2').reshape(-1)
    return EncodedRoutedExperts(format='base64', dtype='uint16', shape=list(routes.shape),
                                data=base64.b64encode(data).decode('ascii'))


def _decode_routed_experts(value: dict) -> np.ndarray:
    shape = value.get('shape')
    data = value.get('data')
    if value.get('format') != 'base64' or value.get('dtype') != 'uint16' or not isinstance(data, str):
        raise ValueError('Invalid routed experts encoding')
    if not isinstance(shape, list) or len(shape) != 3 or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError('Invalid routed experts shape')
    raw = base64.b64decode(data, validate=True)
    if len(raw) != math.prod(shape) * 2:
        raise ValueError('Routed experts byte count does not match shape')
    return np.frombuffer(raw, dtype='<u2').reshape(shape)
