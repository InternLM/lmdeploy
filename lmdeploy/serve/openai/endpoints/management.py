# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import asyncio
import os
from functools import wraps
from http import HTTPStatus

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response

from lmdeploy.serve.core.exceptions import RequestError
from lmdeploy.serve.openai.errors import create_error_response, create_request_error_response
from lmdeploy.serve.openai.protocol import (
    AbortRequest,
    DestroyWeightsUpdateGroupRequest,
    InitWeightsUpdateGroupRequest,
    UpdateParamsRequest,
    UpdateWeightsFromDistributedRequest,
    UpdateWeightsFromIPCRequest,
    UpdateWeightsFromIPCStatus,
)
from lmdeploy.serve.utils.server_utils import validate_json_request


def register_health(router: APIRouter, server_context) -> None:
    """Mount /health on the public inference port; it is not a management
    endpoint and stays reachable without the management gate."""

    @router.get('/health')
    async def health() -> JSONResponse:
        """Health check."""
        monitor = server_context.health_monitor
        if monitor is None:
            data = dict(status='unhealthy',
                        message='Engine health monitor is not initialized.')
            return JSONResponse(jsonable_encoder(data),
                                status_code=HTTPStatus.SERVICE_UNAVAILABLE)
        data = monitor.snapshot()
        if data['status'] == 'unhealthy':
            data = await monitor.refresh_snapshot()
        status_code = HTTPStatus.OK if data['status'] in (
            'healthy', 'sleeping') else HTTPStatus.SERVICE_UNAVAILABLE
        return JSONResponse(jsonable_encoder(data), status_code=status_code)


def register(router: APIRouter, server_context) -> None:
    """Register the management plane: weight updates, lifecycle control and
    the PD control plane. Callers must place these endpoints behind
    ``ManagementGuardMiddleware`` (auto mode: main port; separate-port mode:
    the dedicated management app)."""

    lifecycle_lock = asyncio.Lock()
    inflight = set()  # Keep admitted operations alive even if their HTTP waiter leaves.

    def finished(task):
        """Release admission when the operation itself is done."""
        inflight.remove(task)
        lifecycle_lock.release()

    def report_detached_error(task):
        """Report failures with no HTTP waiter left to observe them."""
        if not task.cancelled() and (error := task.exception()) is not None:
            task.get_loop().call_exception_handler({
                'message': 'Lifecycle operation failed after HTTP cancellation', 'exception': error, 'task': task,
            })

    def serialize_lifecycle(handler):
        """Keep version admission, session shutdown and weight/KV transitions
        ordered."""
        @wraps(handler)
        async def serialized(*args, **kwargs):
            # Queued requests remain cancellable. Once admitted, the operation
            # owns the lock until the RPC and completion bookkeeping finish.
            await lifecycle_lock.acquire()
            try:
                task = asyncio.create_task(handler(*args, **kwargs))
            except BaseException:
                lifecycle_lock.release()
                raise
            inflight.add(task)
            task.add_done_callback(finished)
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                task.add_done_callback(report_detached_error)
                raise

        return serialized

    @router.get('/health')
    async def health() -> JSONResponse:
        """Health check."""
        monitor = server_context.health_monitor
        if monitor is None:
            data = dict(status='unhealthy',
                        message='Engine health monitor is not initialized.')
            return JSONResponse(jsonable_encoder(data),
                                status_code=HTTPStatus.SERVICE_UNAVAILABLE)
        data = monitor.snapshot()
        if data['status'] == 'unhealthy':
            data = await monitor.refresh_snapshot()
        status_code = HTTPStatus.OK if data['status'] in (
            'healthy', 'sleeping') else HTTPStatus.SERVICE_UNAVAILABLE
        return JSONResponse(jsonable_encoder(data), status_code=status_code)

    @router.get('/terminate')
    async def terminate():
        """Terminate server."""
        import signal

        if not server_context.allow_terminate_by_client:
            return create_error_response(
                HTTPStatus.BAD_REQUEST,
                'The server can not be terminated. Please add --allow-terminate-by-client when start the server.'
            )
        os.kill(os.getpid(), signal.SIGTERM)
        return Response(status_code=200)

    @router.post('/update_weights',
                 dependencies=[Depends(validate_json_request)])
    @serialize_lifecycle
    async def update_params(request: UpdateParamsRequest,
                      raw_request: Request = None):
        """Update weights for the model."""
        async_engine = server_context.async_engine
        weights_offloaded = (
            getattr(async_engine, 'backend', None) == 'pytorch'
            and 'weights' in getattr(async_engine, 'sleeping_tags', ())
            and (
                getattr(async_engine, '_sleep_request', None) is not None
                or getattr(async_engine, '_initial_offload_pending', None) is False
            )
        )
        if weights_offloaded:
            return create_error_response(
                HTTPStatus.BAD_REQUEST,
                'Model weights are offloaded (sleeping). Call POST /wakeup?tags=weights before POST /update_weights.',
            )
        await run_in_threadpool(async_engine.engine.update_params, request)
        if request.finished and hasattr(async_engine.engine, 'complete_weights_update'):
            async_engine.complete_weights_update()
        return JSONResponse(content=None)

    def _check_pytorch_backend_for_disagg_weight_update():
        """Disaggregated weight-update endpoints are PyTorch-backend only for
        now."""
        backend = getattr(server_context.async_engine, 'backend', None)
        if backend != 'pytorch':
            return create_error_response(
                HTTPStatus.NOT_IMPLEMENTED,
                f'Disaggregated weight-update endpoints require backend="pytorch", got {backend!r}.'
            )
        return None

    @router.get('/update_weights_from_ipc', response_model=UpdateWeightsFromIPCStatus)
    async def get_update_weights_from_ipc_status():
        """Check whether checkpoint-engine can safely start an IPC update."""
        async_engine = server_context.async_engine
        backend = getattr(async_engine, 'backend', None)
        backend_config = getattr(async_engine, 'backend_config', None)
        device_type = getattr(backend_config, 'device_type', None)
        if backend != 'pytorch' or device_type != 'cuda':
            return UpdateWeightsFromIPCStatus(
                ready=False,
                message='checkpoint-engine IPC updates require backend="pytorch" and device_type="cuda".',
                backend=backend,
                device_type=device_type,
                is_sleeping=async_engine.is_sleeping,
                sleeping_tags=sorted(async_engine.sleeping_tags),
            )

        worker_statuses = await async_engine.engine.get_checkpoint_engine_status()
        worker_ready = bool(worker_statuses) and all(item['ready'] for item in worker_statuses)
        lifecycle_ready = async_engine.is_sleeping and 'kv_cache' in async_engine.sleeping_tags
        ready = worker_ready and lifecycle_ready
        if not worker_ready:
            message = next((item['message'] for item in worker_statuses if not item['ready']),
                           'No checkpoint-engine workers are available.')
        elif not lifecycle_ready:
            message = ('Engine must be sleeping with kv_cache unavailable. For online updates call '
                       'POST /sleep, then POST /wakeup?tags=weights.')
        else:
            message = 'checkpoint-engine IPC receiver is ready.'
        versions = {item['checkpoint_engine_version'] for item in worker_statuses
                    if item['checkpoint_engine_version'] is not None}
        version = next(iter(versions)) if len(versions) == 1 else ','.join(sorted(versions)) or None
        return UpdateWeightsFromIPCStatus(
            ready=ready,
            message=message,
            backend=backend,
            device_type=device_type,
            checkpoint_engine_version=version,
            is_sleeping=async_engine.is_sleeping,
            sleeping_tags=sorted(async_engine.sleeping_tags),
            device_uuids=[item['device_uuid'] for item in worker_statuses],
            worker_ranks=[item['rank'] for item in worker_statuses],
        )

    @router.post('/update_weights_from_ipc',
                 dependencies=[Depends(validate_json_request)])
    @serialize_lifecycle
    async def update_weights_from_ipc(request: UpdateWeightsFromIPCRequest,
                                      raw_request: Request = None):
        """Receive weights from checkpoint-engine through CUDA IPC."""
        err = _check_pytorch_backend_for_disagg_weight_update()
        if err is not None:
            return err
        async_engine = server_context.async_engine
        device_type = getattr(async_engine.backend_config, 'device_type', None)
        if device_type != 'cuda':
            return create_error_response(
                HTTPStatus.NOT_IMPLEMENTED,
                f'checkpoint-engine IPC updates require device_type="cuda", got {device_type!r}.')

        reject_reason = None
        if not async_engine.is_sleeping or 'kv_cache' not in async_engine.sleeping_tags:
            reject_reason = ('Engine is not prepared for a checkpoint-engine update. Call POST /sleep and '
                             'POST /wakeup?tags=weights before updating online.')
        success, message = await async_engine.engine.update_weights_from_ipc(request, reject_reason)
        if success:
            async_engine.complete_weights_update()
        return JSONResponse(
            content={'success': success, 'message': message},
            status_code=HTTPStatus.OK if success else HTTPStatus.BAD_REQUEST)

    @router.post('/init_weights_update_group',
                 dependencies=[Depends(validate_json_request)])
    @serialize_lifecycle
    async def init_weights_update_group(request: InitWeightsUpdateGroupRequest,
                                        raw_request: Request = None):
        """Initialize the torch.distributed process group used by an external
        trainer to broadcast weights into this rollout engine."""
        err = _check_pytorch_backend_for_disagg_weight_update()
        if err is not None:
            return err
        success, message = await server_context.async_engine.engine.init_weights_update_group(
            request)
        content = {'success': success, 'message': message}
        return JSONResponse(
            content=content,
            status_code=200 if success else HTTPStatus.BAD_REQUEST)

    @router.post(
        '/update_weights_from_distributed',
        dependencies=[Depends(validate_json_request)],
        description=('Receive a bucket of weights through a previously initialized weights-\n'
                     'update group and load them into the running model.'))
    @serialize_lifecycle
    async def update_weights_from_distributed(
            request: UpdateWeightsFromDistributedRequest,
            raw_request: Request = None):
        """Receive a bucket of weights through a previously initialized
        weights- update group and load them into the running model."""
        err = _check_pytorch_backend_for_disagg_weight_update()
        if err is not None:
            return err
        async_engine = server_context.async_engine
        success, message = await async_engine.engine.update_weights_from_distributed(request)
        if success and request.finished:
            # Receiving every bucket initializes weights but must not wake KV cache.
            # Keep the same lifecycle contract as checkpoint-engine IPC updates.
            async_engine.complete_weights_update()
        content = {'success': success, 'message': message}
        return JSONResponse(
            content=content,
            status_code=200 if success else HTTPStatus.BAD_REQUEST)

    @router.post('/destroy_weights_update_group',
                 dependencies=[Depends(validate_json_request)])
    @serialize_lifecycle
    async def destroy_weights_update_group(
            request: DestroyWeightsUpdateGroupRequest,
            raw_request: Request = None):
        """Tear down a previously initialized weights-update group."""
        err = _check_pytorch_backend_for_disagg_weight_update()
        if err is not None:
            return err
        success, message = await server_context.async_engine.engine.destroy_weights_update_group(
            request)
        content = {'success': success, 'message': message}
        return JSONResponse(
            content=content,
            status_code=200 if success else HTTPStatus.BAD_REQUEST)

    @router.post('/sleep', dependencies=[Depends(validate_json_request)])
    @serialize_lifecycle
    async def sleep(raw_request: Request = None):
        level = raw_request.query_params.get('level', '1')
        try:
            level = int(level)
        except (TypeError, ValueError):
            return create_error_response(
                HTTPStatus.BAD_REQUEST,
                'The "level" query parameter must be an integer.')
        if level not in (1, 2):
            return create_error_response(
                HTTPStatus.BAD_REQUEST,
                'The "level" query parameter must be 1 or 2.')
        async_engine = server_context.async_engine
        weight_version = raw_request.query_params.get('weight_version')
        if weight_version is not None:
            try:
                await async_engine.sleep(level, weight_version=weight_version)
            except RequestError as exc:
                return create_request_error_response(exc, param='weight_version')
        else:
            try:
                await async_engine.sleep(level)
            except RequestError as exc:
                return create_error_response(exc.status_code, exc.message)
        return Response(status_code=200)

    @router.post('/wakeup', dependencies=[Depends(validate_json_request)])
    @serialize_lifecycle
    async def wakeup(raw_request: Request = None):
        tags = raw_request.query_params.getlist('tags')
        tags = tags or None
        server_context.async_engine.wakeup(tags)
        return Response(status_code=200)

    @router.get('/is_sleeping')
    async def is_sleeping():
        is_sleeping = server_context.async_engine.is_sleeping
        return JSONResponse(content={'is_sleeping': is_sleeping})

    @router.post('/abort_request')
    async def abort_request(request: AbortRequest,
                            raw_request: Request = None):
        """Abort an ongoing request."""
        if not server_context.enable_abort_handling:
            return Response(
                status_code=501,
                content=
                'This server does not support abort requests. Enable with --enable-abort-handling flag.'
            )

        if request.abort_all:
            await server_context.async_engine.stop_all_session()
        else:
            session = server_context.find_session(request.session_id)
            if session is None:
                return create_error_response(
                    HTTPStatus.BAD_REQUEST,
                    f'Session {request.session_id} not found.')
            await session.async_abort()
            session_mgr = server_context.session_manager
            session_mgr.remove(session)
        return Response(status_code=200)
