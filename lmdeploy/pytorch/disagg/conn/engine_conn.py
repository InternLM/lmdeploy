# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import errno
import os
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from uuid import uuid4

import zmq
import zmq.asyncio
from pydantic import ValidationError

from lmdeploy.logger import get_logger
from lmdeploy.pytorch.disagg.config import PD_RELEASE_TIMEOUT
from lmdeploy.pytorch.disagg.conn.protocol import (
    DistServeCacheFreeRequest,
    DistServeConnectionRequest,
    DistServeConnectionResponse,
    DistServeConnectionStatus,
    DistServeDropConnectionRequest,
    DistServeEngineEndpointInfo,
    DistServeInitRequest,
    DistServeInitResponse,
    DistServeKVTransferEndpointInfo,
    PDControlRequest,
)

if TYPE_CHECKING:
    from lmdeploy.pytorch.engine.engine import Engine

logger = get_logger('lmdeploy')

_RETRYABLE_ZMQ_ERRORS = {
    errno.EAGAIN, errno.EINTR, errno.ECONNRESET, errno.ECONNREFUSED,
    errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT,
}


@dataclass
class _PendingControl:
    request: PDControlRequest
    future: asyncio.Future | None
    retry_until: float
    ready_at: float = 0.0
    ack_deadline: float | None = None


@dataclass
class _ControlChannel:
    """One peer owns its pending controls and one delivery/retry task."""

    batched: bool = False
    pending: dict[str, _PendingControl] = field(default_factory=dict)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None


class EngineP2PConnection:

    def __init__(self, engine: 'Engine'):
        self.engine: Engine = engine
        self.p2p_conn_ctx: dict[str, zmq.asyncio.Context] = {}
        self.p2p_sender: dict[str, zmq.asyncio.Socket] = {}
        self.p2p_receiver: dict[str, zmq.asyncio.Socket] = {}
        self.cache_schema = ''
        self._control_channels: dict[str, _ControlChannel] = {}
        self._initializations = {}
        self._receiver_tasks = {}
        self._connected_addresses = {}
        self.local_engine_id = ''

        self.use_unique_kvtransfer_engine = os.environ.get('LMDEPLOY_USE_UNIQUE_KVTRANSFER_ENGINE', False)

    def p2p_initialize(self, init_request: DistServeInitRequest):
        from lmdeploy.pytorch.engine.executor.dist_utils import find_available_port

        if init_request.local_engine_config.engine_epoch != self.engine.scheduler.pd_coordinator.epoch:
            raise ValueError('PD local engine incarnation has changed; refresh engine_info.')
        local_tp = self.engine.dist_config.attn_tp
        remote_tp = init_request.remote_engine_config.tp_size
        if init_request.local_engine_config.tp_size != local_tp or remote_tp != local_tp:
            raise ValueError(f'PD requires matching attention TP before connecting (local={local_tp}, '
                             f'advertised={init_request.local_engine_config.tp_size}, remote={remote_tp}).')
        self.local_engine_id = init_request.local_engine_id
        peer = init_request.remote_engine_id
        identity = (peer, init_request.remote_engine_config.engine_epoch)
        receiver_task = self._receiver_tasks.get(peer)
        if (identity in self._initializations and (receiver_task is None or not receiver_task.done())
                and not self.p2p_sender[peer].closed and not self.p2p_receiver[peer].closed):
            return self._initializations[identity]
        if peer in self.p2p_conn_ctx:
            self.zmq_disconnect(peer)
        ctx = zmq.asyncio.Context(2)
        sender = ctx.socket(zmq.PUSH)
        sender_port = find_available_port()
        sender_hostname = urlparse(init_request.local_engine_id).hostname
        zmq_address = f'tcp://{sender_hostname}:{sender_port}'
        sender.bind(zmq_address)
        receiver = ctx.socket(zmq.PULL)

        self.p2p_conn_ctx[init_request.remote_engine_id] = ctx
        self.p2p_sender[init_request.remote_engine_id] = sender
        self.p2p_receiver[init_request.remote_engine_id] = receiver

        kvtransfer_endpoint_info: list[DistServeKVTransferEndpointInfo] = self.engine.executor.p2p_initialize(
            init_request)
        if kvtransfer_endpoint_info[0].version == 2:
            self.cache_schema = kvtransfer_endpoint_info[0].cache_schema

        response = DistServeInitResponse(engine_endpoint_info=DistServeEngineEndpointInfo(zmq_address=zmq_address),
                                          kvtransfer_endpoint_info=kvtransfer_endpoint_info,
                                          status=DistServeConnectionStatus.SUCCESS)
        self._initializations[identity] = response
        self._control_channels[peer] = _ControlChannel(
            batched=init_request.remote_engine_config.control_batch_version >= 1)
        return response

    def p2p_connect(self, conn_request: DistServeConnectionRequest):
        # A v2 endpoint list describes one replica, independent of the DP rank.
        # Reject a partial TP group before disconnecting a healthy peer.
        endpoints = conn_request.remote_kvtransfer_endpoint_info
        if self.cache_schema:
            if len(endpoints) != self.engine.dist_config.attn_tp:
                raise ValueError(f'PD expected {self.engine.dist_config.attn_tp} attention TP endpoints, '
                                 f'got {len(endpoints)}.')
            if any(ep.version != 2 or ep.cache_schema != self.cache_schema for ep in endpoints):
                raise ValueError('PD endpoint version or cache schema mismatch across attention TP ranks.')
        peer = conn_request.remote_engine_id
        address = conn_request.remote_engine_endpoint_info.zmq_address
        if self._connected_addresses.get(peer) == address:
            return DistServeConnectionResponse(status=DistServeConnectionStatus.SUCCESS)
        previous_address = self._connected_addresses.get(peer)
        if previous_address is not None:
            self.p2p_receiver[peer].disconnect(previous_address)
            self._receiver_tasks.pop(peer).cancel()
        self.p2p_receiver[peer].connect(address)
        self.engine.executor.p2p_connect(remote_engine_id=peer, conn_request=endpoints)
        event_loop = asyncio.get_event_loop()
        self._receiver_tasks[peer] = event_loop.create_task(self.handle_zmq_recv(peer))
        self._connected_addresses[peer] = address
        return DistServeConnectionResponse(status=DistServeConnectionStatus.SUCCESS)

    def p2p_drop_connect(self, drop_conn_request: DistServeDropConnectionRequest):
        # Cleanup from an older handshake must not close a replacement channel.
        if (drop_conn_request.engine_epoch
                and drop_conn_request.engine_epoch != self.engine.scheduler.pd_coordinator.epoch):
            return {'success': True}
        if (drop_conn_request.remote_engine_epoch
                and any(peer == drop_conn_request.remote_engine_id and epoch != drop_conn_request.remote_engine_epoch
                        for peer, epoch in self._initializations)):
            return {'success': True}
        # TODO (JimyMa): drop RDMA Connection
        self.zmq_disconnect(drop_conn_request.remote_engine_id)
        return {'success': True}

    def connected_peer_epochs(self):
        """Expose live peer incarnations for Router's background discovery."""
        return {peer: epoch for peer, epoch in self._initializations
                if peer in self._connected_addresses and not self._receiver_tasks[peer].done()
                and not self.p2p_sender[peer].closed and not self.p2p_receiver[peer].closed}

    async def zmq_send(self, remote_engine_id: str, remote_session_id: int):
        req = DistServeCacheFreeRequest(remote_engine_id=remote_engine_id, remote_session_id=remote_session_id)
        # Use JSON rather than pickle on the wire: recv_pyobj() uses pickle.loads() on
        # peer-supplied bytes (RCE risk), and send_pyobj() produces that pickle format.
        await self.p2p_sender[remote_engine_id].send_json(req.model_dump())

    async def control(self, remote_engine_id: str, request: PDControlRequest):
        """Await an owner acknowledgment; sending a grant is not acquiring
        it."""
        future = asyncio.get_running_loop().create_future()
        self._enqueue_control(remote_engine_id, _PendingControl(request, future, retry_until=0))
        try:
            return await future
        finally:
            # A lease deadline can cancel this wait before the channel's ACK timeout.
            channel = self._control_channels.get(remote_engine_id)
            if future.cancelled() and channel is not None:
                channel.changed.set()

    def queue_control(self, peer: str, request: PDControlRequest):
        """Deliver a terminal notification with bounded retries, without a per-
        transfer task.

        Paging remains the resource owner.
        """
        self._enqueue_control(peer, _PendingControl(request, None, monotonic() + PD_RELEASE_TIMEOUT))

    def _enqueue_control(self, peer, pending):
        channel = self._control_channels.get(peer)
        if channel is None:
            channel = self._control_channels[peer] = _ControlChannel()
        request_id = uuid4().hex
        channel.pending[request_id] = pending
        channel.changed.set()
        if channel.task is None or channel.task.done():
            channel.task = asyncio.create_task(self._deliver_controls(peer, channel), name=f'PDControl:{peer}')

    def _control_failed(self, channel, request_id, error):
        pending = channel.pending[request_id]
        if (pending.future is None and isinstance(error, (asyncio.TimeoutError, ConnectionError))
                and monotonic() < pending.retry_until):
            pending.ack_deadline = None
            pending.ready_at = monotonic() + 5
            logger.warning('PD %s %s acknowledgment failed: %s',
                           pending.request.transfer_id, pending.request.action, error)
            return
        del channel.pending[request_id]
        if pending.future is not None:
            if not pending.future.done():
                pending.future.set_exception(error)
        else:
            logger.warning('PD %s %s notification ended: %s',
                           pending.request.transfer_id, pending.request.action, error)

    async def _deliver_controls(self, peer, channel):
        """Coalesce ready items per peer; a slow ACK never blocks newer sends.

        Each item keeps its identity across retries. Late ACKs and errors apply only to that item, including when
        another item in its batch was rejected.
        """
        while channel.pending:
            channel.changed.clear()
            now = monotonic()
            for request_id, pending in list(channel.pending.items()):
                if pending.future is not None and pending.future.cancelled():
                    del channel.pending[request_id]
                elif pending.ack_deadline is not None and now >= pending.ack_deadline:
                    self._control_failed(channel, request_id, asyncio.TimeoutError('PD control ACK timed out.'))
                elif pending.future is None and now >= pending.retry_until:
                    self._control_failed(channel, request_id, asyncio.TimeoutError('PD terminal notification expired.'))
            ready = [(key, item) for key, item in channel.pending.items()
                     if item.ack_deadline is None and item.ready_at <= now]
            batch_size = 256 if channel.batched else 1
            for start in range(0, len(ready), batch_size):
                batch = ready[start:start + batch_size]
                controls = [dict(request_id=key, control=item.request.model_dump()) for key, item in batch]
                payload = (dict(kind='pd_controls', controls=controls) if channel.batched
                           else dict(kind='pd_control', **controls[0]))
                try:
                    sender = self.p2p_sender.get(peer)
                    if sender is None:
                        raise ConnectionError(f'PD control peer is not connected: {peer}')
                    await asyncio.wait_for(sender.send_json(payload), timeout=5)
                except Exception as error:
                    # Retry transport interruptions, not invalid sockets, context teardown,
                    # serialization errors or programming errors. Do not strand other items.
                    if isinstance(error, zmq.ZMQError) and error.errno in _RETRYABLE_ZMQ_ERRORS:
                        error = ConnectionError(f'PD control to {peer} failed: {error}')
                    for key, _ in batch:
                        if key in channel.pending:
                            self._control_failed(channel, key, error)
                else:
                    for key, pending in batch:
                        if key in channel.pending:
                            pending.ack_deadline = monotonic() + 30
            if channel.pending:
                wake_at = min(item.ack_deadline if item.ack_deadline is not None else item.ready_at
                              for item in channel.pending.values())
                try:
                    await asyncio.wait_for(channel.changed.wait(), timeout=max(0, wake_at - monotonic()))
                except asyncio.TimeoutError:
                    pass

    def apply_control(self, request: PDControlRequest):
        if request.action == 'claim':
            health = self.engine.get_local_health_status()
            if not health['alive']:
                raise ValueError(health['message'])
        sequence = self.engine.scheduler.pd_coordinator.control(request)
        if sequence is not None:
            self.engine.scheduler.end_session(sequence.session_id)

    async def handle_zmq_recv(self, remote_engine_id: str):
        receiver = self.p2p_receiver[remote_engine_id]
        while True:
            # recv_json() decodes with json.loads (no code execution); model_validate
            # then enforces the DistServeCacheFreeRequest schema before the payload is
            # used, replacing the old recv_pyobj() -> pickle.loads() RCE path. Malformed
            # or off-schema payloads are logged and skipped so a single bad message
            # cannot tear down the receive loop.
            try:
                raw = await receiver.recv_json()
                if raw.get('kind') in ('pd_ack', 'pd_acks'):
                    channel = self._control_channels[remote_engine_id]
                    for ack in raw['acks'] if raw['kind'] == 'pd_acks' else [raw]:
                        request_id = ack['request_id']
                        pending = channel.pending.get(request_id)
                        if pending is None:
                            continue
                        if ack['error']:
                            self._control_failed(channel, request_id, ValueError(ack['error']))
                        else:
                            del channel.pending[request_id]
                            if pending.future is not None and not pending.future.done():
                                pending.future.set_result(None)
                    channel.changed.set()
                    continue
                if raw.get('kind') in ('pd_control', 'pd_controls'):
                    acks = []
                    for item in raw['controls'] if raw['kind'] == 'pd_controls' else [raw]:
                        error = ''
                        try:
                            self.apply_control(PDControlRequest.model_validate(item['control']))
                        except ValueError as exc:
                            error = str(exc)
                        acks.append(dict(request_id=item['request_id'], error=error))
                    await asyncio.wait_for(self.p2p_sender[remote_engine_id].send_json(
                        dict(kind='pd_acks', acks=acks) if raw['kind'] == 'pd_controls'
                        else dict(kind='pd_ack', **acks[0])), timeout=5)
                    continue
                req = DistServeCacheFreeRequest.model_validate(raw)
            except (asyncio.TimeoutError, ConnectionError, zmq.ZMQError) as error:
                if isinstance(error, zmq.ZMQError) and error.errno not in _RETRYABLE_ZMQ_ERRORS:
                    raise
                # The sender retries an unconfirmed control. Keep receiving after a
                # transient read/ACK-send error so that retry can reach its owner.
                logger.warning('PD control channel interrupted: peer=%s error=%s', remote_engine_id, error)
                await asyncio.sleep(.1)
                continue
            except (ValueError, ValidationError) as e:
                logger.error(f'invalid zmq request from {remote_engine_id}: {e}')
                continue
            session_id = req.remote_session_id
            if not self.engine.end_session(session_id=session_id):
                logger.error(f'invalid free, {remote_engine_id}, {session_id}')

    def zmq_disconnect(self, remote_engine_id: str):
        channel = self._control_channels.pop(remote_engine_id, None)
        if channel is not None:
            if channel.task is not None:
                channel.task.cancel()
            for pending in channel.pending.values():
                if pending.future is not None and not pending.future.done():
                    pending.future.set_exception(ConnectionError(f'PD peer disconnected: {remote_engine_id}'))
        if remote_engine_id not in self.p2p_conn_ctx:
            return
        task = self._receiver_tasks.pop(remote_engine_id, None)
        if task is not None:
            task.cancel()
        self.p2p_receiver.pop(remote_engine_id).close(linger=0)
        self.p2p_sender.pop(remote_engine_id).close(linger=0)
        self.p2p_conn_ctx.pop(remote_engine_id).term()
        self._connected_addresses.pop(remote_engine_id, None)
        self._initializations = {key: value for key, value in self._initializations.items()
                                 if key[0] != remote_engine_id}

    def reset(self):
        for peer in set(self.p2p_conn_ctx) | set(self._control_channels):
            self.zmq_disconnect(peer)
        self.cache_schema = ''
