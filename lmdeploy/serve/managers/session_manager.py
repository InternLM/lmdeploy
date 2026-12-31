# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import asyncio
import itertools
import weakref
from contextlib import asynccontextmanager
from typing import Any

from lmdeploy.messages import GenerationConfig, Response
from lmdeploy.metrics.metrics_processor import metrics_processor
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError, SafeRunException
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')


class Session:
    """Session for the engine."""

    def __init__(self, session_id: int, session_mgr: SessionManager, **kwargs):
        self.session_id = session_id
        self.prompt: Any = None
        self.response: Response | None = None
        self.history: list[tuple[Any, str]] = []
        self.gen_config: GenerationConfig | None = None
        # Set by api_server to AsyncEngine.epoch when a request binds a session;
        # generate() drops work if stop_all_session() bumped epoch after bind.
        self.epoch: int | None = None
        # event to wait for the session to be active
        self._active: asyncio.Event | None = None
        # Set when abort is requested while no engine handle is attached
        # (e.g. a request suspended in AsyncEngine.generate across wakeup).
        self.abort_event = asyncio.Event()
        self._abort_events: weakref.WeakSet[asyncio.Event] = weakref.WeakSet()
        # Callback slot bound by ChatRunner to check client disconnection while
        # a request frame is suspended in generate().
        self._is_disconnected = None
        self._handle = None  # inference instance
        self._active_request = False
        self.output_error = False
        self._session_mgr: SessionManager = weakref.ref(session_mgr)
        self._remove_on_request_exit = False
        self.update(**kwargs)

    def bind_abort(self) -> asyncio.Event:
        """Create and register a per-request cancellation event."""
        event = asyncio.Event()
        if self._handle is None and not self._active_request and not self._abort_events:
            self.abort_event = event
        self._abort_events.add(event)
        return event

    def unbind_abort(self, event: asyncio.Event | None) -> None:
        """Unregister a completed or failed request's cancellation event."""
        if event is None:
            return
        self._abort_events.discard(event)
        if self.abort_event is event and event.is_set():
            self.abort_event = asyncio.Event()

    def update(self, **kwargs):
        """Update the session."""
        self.prompt = kwargs.get('prompt', self.prompt)
        self.response = kwargs.get('response', self.response)
        self.gen_config = kwargs.get('gen_config', self.gen_config)

    def __repr__(self) -> str:
        """Return a string representation of the Session object."""
        return (f'Session(session_id={self.session_id}, '
                f'history_len={len(self.history)}, '
                f'has_response={self.response is not None}, '
                f'has_gen_config={self.gen_config is not None})')

    def __str__(self) -> str:
        """Return a human-readable string representation of the Session."""
        res = f'Session(id={self.session_id})'
        if self.history:
            res += '\nHistory:\n'
            for user, assistant in self.history:
                if isinstance(user, list):
                    user = str(user)
                res += f'USER: \n{user}\nASSISTANT: \n{assistant}\n'
        return res

    def reset(self):
        """Reset the session to initial state.

        This method resets all session data (prompt, response, history, etc.) but keeps the session_id.
        """
        self.prompt = None
        self.response = None
        self.history = []
        self.gen_config = None
        self.epoch = None
        self._active = None
        self.abort_event = asyncio.Event()
        self._abort_events.clear()
        self._is_disconnected = None
        self._handle = None
        self._active_request = False
        self._session_mgr = None
        self._remove_on_request_exit = False
        logger.debug(f'Session {self.session_id} has been reset.')

    @asynccontextmanager
    async def request_handle(self, *, pd_receive=False):
        if self._handle is not None:
            raise RequestError(
                ErrorCode.REQUEST_CONFLICT,
                f'Session {self.session_id} already has an active request.')
        logger.debug(f'[request_handle] session {self.session_id} acquiring an instance')

        hnd_pool = self._session_mgr().request_handle_pool
        self._handle = await hnd_pool.get(pd_receive=pd_receive)
        self.output_error = False
        self._active = asyncio.Event()
        logger.debug(f'[request_handle] session {self.session_id} acquired an instance')
        try:
            yield self._handle
        except SafeRunException:
            pass
        except (asyncio.CancelledError, GeneratorExit) as e:
            logger.exception(f'[request_handle] session {self.session_id} exception caught: {e}')
            await self._handle.async_cancel(self.session_id)
        except Exception as e:
            logger.exception(f'[request_handle] session {self.session_id} exception caught: {e}')
            raise
        finally:
            logger.debug(f'[request_handle] session {self.session_id} releasing the instance')
            # Return inference instance if it was acquired
            if self._handle is not None:
                hnd_pool.put(self._handle)
                self._handle = None
            # MUST set the signal after releasing the instance to avoid race condition
            self._active.set()
            if self._remove_on_request_exit and self._session_mgr is not None:
                self._remove_on_request_exit = False
                session_mgr = self._session_mgr()
                if session_mgr is not None:
                    session_mgr.remove(self)

    async def async_abort(self):
        """Abort the session."""
        logger.debug(f'[session] Aborting session {self.session_id}, epoch={self.epoch}')
        self.abort_event.set()
        for event in list(self._abort_events):
            event.set()
        if self._handle is not None:
            await self._handle.async_cancel(self.session_id)

    async def async_close(self):
        """Close request bookkeeping for the session."""
        logger.info(f'[session] Ending session {self.session_id}')
        if self._handle is not None:
            await self.async_abort()
            await self._active.wait()
        else:
            self.abort_event.set()
            for event in list(self._abort_events):
                event.set()
        session_mgr_ref = self._session_mgr
        session_mgr = session_mgr_ref() if session_mgr_ref is not None else None
        if session_mgr is not None:
            session_mgr.remove(self)
        self.reset()

    def abort(self):
        """Abort the session in sync mode."""
        if self._session_mgr is not None:
            self._run(self.async_abort()).result()

    def close(self):
        """End the session in sync mode."""
        if self._session_mgr is not None:
            self._run(self.async_close()).result()

    def _run(self, coro):
        assert self._session_mgr is not None, 'Session manager is not initialized'
        return asyncio.run_coroutine_threadsafe(coro, self._session_mgr().loop)


class RequestHandlePool:
    """Manages a pool of request handles for concurrent request processing.

    Ordinary requests reuse a fixed-size pool. PD receivers use separately bounded
    transient handles so they can reach the engine's lease loop while its execution
    batch is full. Both kinds are counted until the request exits.

    Each session or request should acquire a handle from the pool before inference and
    return it after completion. The manager supports:
    - Pool-based handle allocation and deallocation
    - Lazy initialization of the async queue (required for asyncio.Queue)
    - Handle rebuilding after engine wakeup (e.g., turbomind backend)
    - Complete pool cleanup

    Args:
        engine (AsyncEngine): The async inference engine that creates handles.
        size (int): The size of the handle pool, typically set to max_batch_size.

    Note:
        The pool queue is lazily initialized on first access via `get()` method,
        as `asyncio.Queue` must be created within an async context.
    """

    def __init__(self, engine, size: int):
        self.engine = engine
        self.size = size
        self.handles = [engine.create_instance() for _ in range(size)]
        self.pd_handles = {}
        # `asyncio.Queue` must be created in an async context, refer to `get` method
        self.pool: asyncio.Queue = None

    async def get(self, *, pd_receive=False):
        """Get a handle from pool."""
        if pd_receive:
            from lmdeploy.pytorch.envs import pd_max_pending_receives

            # Waiting for a model-sized handle would strand P's export before
            # the scheduler can claim it. These handles own no GPU capacity.
            if len(self.pd_handles) >= pd_max_pending_receives:
                metrics_processor.reject_pd_handle()
                raise RequestError(ErrorCode.ENGINE_UNAVAILABLE, 'PD request handle limit exceeded.')
            handle = self.engine.create_instance()
            self.pd_handles[id(handle)] = handle
            if metrics_processor.enable_metrics:
                metrics_processor.set_dispatched_handles(self.num_dispatched)
            return handle
        # Lazy initialization: create pool on first use
        if self.pool is None:
            self.pool = asyncio.Queue()
            for inst in self.handles:
                self.pool.put_nowait(inst)

        if not metrics_processor.enable_metrics:
            return await self.pool.get()
        with metrics_processor.handle_wait(blocked=self.pool.empty()):
            handle = await self.pool.get()
        metrics_processor.set_dispatched_handles(self.num_dispatched)
        return handle

    def put(self, handle):
        """Put a handle back to the pool."""
        if self.pd_handles.pop(id(handle), None) is None and handle is not None and self.pool is not None:
            self.pool.put_nowait(handle)
        if metrics_processor.enable_metrics:
            metrics_processor.set_dispatched_handles(self.num_dispatched)

    @property
    def num_dispatched(self) -> int:
        """Number of handles currently checked out from the pool."""
        return len(self.pd_handles) + (self.size - self.pool.qsize() if self.pool is not None else 0)

    def clear(self):
        """Clear all handles."""
        self.handles = []
        self.pd_handles.clear()
        self.pool = None
        if metrics_processor.enable_metrics:
            metrics_processor.set_dispatched_handles(0)


class SessionManager:
    """Session manager."""

    def __init__(self):
        """Initialize the session manager."""

        self.sessions = {}
        self.session_id_generator = itertools.count(0)
        self.request_handle_pool = None
        self.loop = None
        # user_session_id->session_id. If user specifies
        # a session_id when visiting the api_server's endpoint,
        # we map the user_session_id to the session_id to keep
        # session's id globally identical across different requests.
        self.user_session_id_map = {}
        # session_id->user_session_id map.
        self.session_id_map = {}

    def map_user_session_id(self, user_session_id: int) -> int:
        """Map a user_session_id to a session_id."""
        if user_session_id in self.user_session_id_map:
            raise ValueError(f'User session id {user_session_id} already exists')
        session_id = next(self.session_id_generator)
        self.user_session_id_map[user_session_id] = session_id
        self.session_id_map[session_id] = user_session_id
        return session_id

    def get(self, session_id: int | None = None, create_if_not_exists: bool = True, **kwargs) -> Session | None:
        """Get or create a session."""
        if not create_if_not_exists:
            return self.sessions.get(session_id, None)

        if session_id is None:
            session_id = next(self.session_id_generator)

        if session_id in self.sessions:
            logger.debug(f'[SessionManager] session {session_id} already exists. Updating...')
            session = self.sessions[session_id]
            session.update(**kwargs)
            return session
        else:
            logger.debug(f'[SessionManager] session {session_id} not found. Creating...')
            session = Session(session_id, self, **kwargs)
            self.sessions[session_id] = session
            return session

    async def async_abort_all(self):
        """Abort all sessions."""
        logger.info(f'[SessionManager] aborting all {len(self.sessions)} sessions')
        tasks = []
        for session in list(self.sessions.values()):
            tasks.append(session.async_abort())
        await asyncio.gather(*tasks, return_exceptions=True)
        # Remove sessions without handle (i.e., those that have not started inference or already ended)
        sessions_without_handle = [sid for sid, session in self.sessions.items() if session._handle is None]
        for session_id in sessions_without_handle:
            self.sessions.pop(session_id, None)
            user_session_id = self.session_id_map.pop(session_id, None)
            if user_session_id is not None:
                self.user_session_id_map.pop(user_session_id, None)

    def has(self, session_id):
        return session_id in self.sessions

    def remove(self, session: Session | int | None):
        """Remove a session and its user mapping.

        This method is intentionally idempotent because cancellation cleanup can run from both the engine generator and
        the API streaming wrapper.
        """
        if session is None:
            return
        if isinstance(session, int):
            session_id = session
        else:
            session_id = session.session_id
            current = self.sessions.get(session_id, None)
            if current is not None and current is not session:
                return
        self.sessions.pop(session_id, None)
        user_session_id = self.session_id_map.pop(session_id, None)
        if user_session_id is not None:
            self.user_session_id_map.pop(user_session_id, None)

    def clear(self):
        self.sessions.clear()
        self.user_session_id_map.clear()
        self.session_id_map.clear()
        # reset the session id generator
        self.session_id_generator = itertools.count(0)

    def attach_event_loop(self, loop):
        self.loop = loop

    def build_request_handle_pool(self, engine, size):
        """Build the request handle's pool."""
        self.request_handle_pool = RequestHandlePool(engine, size)
