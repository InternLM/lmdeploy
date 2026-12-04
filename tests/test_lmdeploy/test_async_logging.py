# Copyright (c) OpenMMLab. All rights reserved.
import io
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from lmdeploy._logging import AsyncLogHandler, configure_uvicorn_logging


def record(message='message', args=(), exc_info=None):
    return logging.LogRecord('test', logging.INFO, __file__, 1, message, args, exc_info)


class BlockingStream(io.StringIO):

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def write(self, text):
        self.entered.set()
        if not self.release.wait(10):
            raise TimeoutError('Test did not release logging output')
        return super().write(text)


def finish(handler):
    handler.close()
    if handler._thread is not None:
        handler._thread.join(timeout=2)
        assert not handler._thread.is_alive()


def test_blocked_output_and_full_queue_do_not_block_producers_or_close(monkeypatch):
    stream = BlockingStream()
    errors = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', errors)
    handler = AsyncLogHandler(stream=stream, capacity=2)
    try:
        handler.handle(record('first'))
        assert stream.entered.wait(2)
        handler.handle(record('second'))
        handler.handle(record('third'))
        started = time.monotonic()
        for _ in range(1000):
            handler.handle(record('overflow'))
        # logging.shutdown invokes these operations while holding handler.lock.
        handler.acquire()
        try:
            handler.flush()
            handler.close()
        finally:
            handler.release()
        assert time.monotonic() - started < 0.5
        assert handler.dropped_records == 1000
        assert errors.getvalue() == ''
    finally:
        stream.release.set()
        finish(handler)
    assert stream.getvalue() == 'first\nsecond\nthird\n'


@pytest.mark.parametrize('failure', ['format', 'write', 'flush'])
def test_output_failure_is_silent_and_writer_recovers(monkeypatch, failure):
    class FailingStream(io.StringIO):
        failed = False

        def write(self, text):
            if failure == 'write' and not self.failed:
                self.failed = True
                raise OSError('broken output')
            return super().write(text)

        def flush(self):
            if failure == 'flush' and not self.failed:
                self.failed = True
                raise OSError('broken flush')

    class BadMessage:
        def __str__(self):
            raise ValueError('broken formatter input')

    errors = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', errors)
    stream = FailingStream()
    handler = AsyncLogHandler(stream=stream)
    handler.handle(record(BadMessage() if failure == 'format' else 'first'))
    handler.handle(record('recovered'))
    finish(handler)
    assert handler.failed_records + handler.dropped_records == 1
    if failure == 'format':
        assert handler.dropped_records == 1
    assert 'recovered\n' in stream.getvalue()
    assert errors.getvalue() == ''


def test_formatting_snapshots_on_producer_thread_and_preserves_traceback():
    stream = io.StringIO()
    handler = AsyncLogHandler(stream=stream)
    producer = threading.get_ident()

    class Message:
        def __str__(self):
            assert threading.get_ident() == producer
            return 'formatted by producer'

    try:
        raise RuntimeError('original exception')
    except RuntimeError:
        handler.handle(record('%s', (Message(),), sys.exc_info()))
    finish(handler)
    assert 'formatted by producer' in stream.getvalue()
    assert 'RuntimeError: original exception' in stream.getvalue()


@pytest.mark.parametrize('field', ['message', 'positional', 'repr', 'mapping', 'extra', 'exception', 'object'])
def test_mutation_after_log_call_cannot_change_queued_text(field):
    stream = BlockingStream()
    handler = AsyncLogHandler(stream=stream)
    state = {'items': [1]}

    class MutableMessage:
        def __str__(self):
            return str(state)

        def __deepcopy__(self, memo):
            raise AssertionError('Logging must not require arbitrary objects to support deepcopy')

    try:
        handler.handle(record('block the writer'))
        assert stream.entered.wait(2)
        if field == 'message':
            item = record(state)
        elif field == 'positional':
            item = record('value=%s', (state,))
        elif field == 'repr':
            item = record('value=%r', (state,))
        elif field == 'mapping':
            item = record('items=%(items)s', (state,))
        elif field == 'extra':
            handler.setFormatter(logging.Formatter('%(context)s: %(message)s'))
            item = record('extra')
            item.context = state
        elif field == 'exception':
            try:
                raise ValueError(state)
            except ValueError:
                item = record('exception', exc_info=sys.exc_info())
        else:
            item = record('value=%s', (MutableMessage(),))
        handler.handle(item)
        # A shallow LogRecord copy leaves all of these mutable values shared.
        state['items'].append(2)
        assert not hasattr(item, 'message')
        assert item.exc_text is None
    finally:
        stream.release.set()
        finish(handler)
    text = stream.getvalue()
    assert '[1]' in text
    assert '[1, 2]' not in text
    assert handler.dropped_records == handler.failed_records == 0


def test_handler_lock_contention_does_not_drop_records():
    stream = io.StringIO()
    handler = AsyncLogHandler(stream=stream)
    entered, done = threading.Event(), threading.Event()

    def log():
        entered.set()
        handler.handle(record('contended'))
        done.set()

    thread = threading.Thread(target=log, daemon=True)
    handler.acquire()
    try:
        thread.start()
        assert entered.wait(2)
        # It should wait for the brief producer critical section, not drop.
        assert not done.wait(0.05)
    finally:
        handler.release()
        thread.join(timeout=2)
        finish(handler)
    assert done.is_set()
    assert stream.getvalue() == 'contended\n'
    assert handler.dropped_records == 0


def test_slow_formatting_does_not_hold_the_enqueue_lock():
    stream = io.StringIO()
    handler = AsyncLogHandler(stream=stream)
    entered, release, fast_done = threading.Event(), threading.Event(), threading.Event()

    class SlowMessage:
        def __str__(self):
            entered.set()
            if not release.wait(10):
                raise TimeoutError('Test did not release formatter')
            return 'slow'

    def log_fast():
        handler.handle(record('fast'))
        fast_done.set()

    slow = threading.Thread(target=lambda: handler.handle(record(SlowMessage())), daemon=True)
    fast = threading.Thread(target=log_fast, daemon=True)
    try:
        slow.start()
        assert entered.wait(2)
        fast.start()
        assert fast_done.wait(1)
    finally:
        release.set()
        slow.join(timeout=2)
        if fast.ident is not None:
            fast.join(timeout=2)
        finish(handler)
    assert stream.getvalue().splitlines() == ['fast', 'slow']
    assert handler.dropped_records == 0


def test_file_creation_and_failure_run_off_the_producer_thread(monkeypatch, tmp_path):
    mkdir = os.makedirs
    producer = threading.get_ident()

    def checked_mkdir(*args, **kwargs):
        assert threading.get_ident() != producer
        return mkdir(*args, **kwargs)

    monkeypatch.setattr(os, 'makedirs', checked_mkdir)
    path = tmp_path / 'logs' / 'server.log'
    handler = AsyncLogHandler(filename=str(path))
    handler.handle(record('file log'))
    finish(handler)
    assert path.read_text() == 'file log\n'

    invalid = AsyncLogHandler(filename=str(path / 'cannot-create'))
    invalid.handle(record('drop'))
    finish(invalid)
    assert invalid.failed_records == 1


def test_uvicorn_formatting_and_application_handlers_are_preserved(monkeypatch):
    output, errors = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setattr(sys, 'stderr', errors)
    app_logger = logging.getLogger('lmdeploy')
    app_handlers = app_logger.handlers[:]
    loggers = [logging.getLogger(name) for name in ('uvicorn', 'uvicorn.access', 'uvicorn.error')]
    for logger in loggers:
        for field in ('handlers', 'level', 'propagate', 'disabled'):
            monkeypatch.setattr(logger, field, getattr(logger, field))
    configure_uvicorn_logging()
    import uvicorn
    uvicorn.Config(lambda: None, log_config=None, log_level='info')
    logging.getLogger('uvicorn.access').info('%s - "%s %s HTTP/%s" %d',
                                           '127.0.0.1:1234', 'GET', '/health', '1.1', 200)
    logging.getLogger('uvicorn.error').error('server error')
    for logger in loggers[:2]:
        finish(logger.handlers[0])
    assert 'GET /health HTTP/1.1' in output.getvalue()
    assert '200 OK' in output.getvalue()
    assert 'server error' in errors.getvalue()
    assert app_logger.handlers == app_handlers
    assert all(not handler._closed for handler in app_handlers)


# Load only the stdlib-only handler in subprocesses, avoiding model imports.
LOAD_HANDLER = f'''
import importlib.util
path = {str(Path(__file__).parents[2] / 'lmdeploy/_logging.py')!r}
spec = importlib.util.spec_from_file_location('async_logging', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
AsyncLogHandler = module.AsyncLogHandler
'''


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX pipe/fork regression')
def test_process_exits_with_stdout_writer_blocked_in_real_os_write():
    code = LOAD_HANDLER + '''
import logging, os, sys, threading
read_fd, write_fd = os.pipe()
os.set_blocking(write_fd, False)
try:
    while True:
        os.write(write_fd, b'x' * 4096)
except BlockingIOError:
    pass
os.set_blocking(write_fd, True)
os.dup2(write_fd, 1)
entered = threading.Event()
write = os.write
def checked_write(fd, data):
    entered.set()
    return write(fd, data)
os.write = checked_write
handler = AsyncLogHandler(stream=sys.stdout, capacity=1)
handler.handle(logging.LogRecord('test', 20, '', 1, 'blocked', (), None))
assert entered.wait(2)
for _ in range(100):
    handler.handle(logging.LogRecord('test', 20, '', 1, 'overflow', (), None))
logging.shutdown()
# Deliberately leave the pipe full and use normal interpreter shutdown.
'''
    subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, timeout=5)


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='requires fork')
def test_fork_restarts_writer_without_replaying_parent_queue(tmp_path):
    path = tmp_path / 'fork.log'
    code = LOAD_HANDLER + f'''
import logging, os
handler = AsyncLogHandler(filename={str(path)!r}, mode='w')
def log(text):
    handler.handle(logging.LogRecord('test', 20, '', 1, text, (), None))
log('parent')
handler._queue.join()
# Deliberately fork with the queue mutex held: the child must replace it.
handler._queue.mutex.acquire()
pid = os.fork()
if pid == 0:
    log('child')
    handler._queue.join()
    os._exit(0)
handler._queue.mutex.release()
_, status = os.waitpid(pid, 0)
assert status == 0
handler.close()
handler._thread.join(2)
'''
    subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, timeout=5)
    assert path.read_text().splitlines() == ['parent', 'child']


@pytest.mark.parametrize('protocol', ['h11', 'httptools'])
def test_api_and_monitoring_health_respond_while_access_output_is_blocked(monkeypatch, protocol):
    import asyncio
    import http.client
    import socket
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import uvicorn
    from fastapi import FastAPI

    from lmdeploy.serve.core.health import EngineHealthMonitor
    from lmdeploy.serve.monitoring import monitoring_server
    from lmdeploy.serve.openai.api_server import ServerContext
    from lmdeploy.serve.openai.endpoints import create_openai_router

    pytest.importorskip(protocol)
    output = BlockingStream()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setattr(sys, 'stderr', io.StringIO())
    loggers = [logging.getLogger(name) for name in ('uvicorn', 'uvicorn.access', 'uvicorn.error')]
    for logger in loggers:
        for field in ('handlers', 'level', 'propagate', 'disabled'):
            monkeypatch.setattr(logger, field, getattr(logger, field))
    configure_uvicorn_logging()
    access = logging.getLogger('uvicorn.access')
    handler = access.handlers[0]

    def get(port):
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=1)
        try:
            connection.request('GET', '/health')
            response = connection.getresponse()
            response.read()
            assert response.status == 200
        finally:
            connection.close()

    async def run():
        engine = SimpleNamespace(is_sleeping=False,
                                 health_probe=AsyncMock(return_value=dict(status='healthy', message='ready')))
        monitor = EngineHealthMonitor(engine)
        await monitor.probe_once()
        context = ServerContext()
        context.health_monitor = monitor
        app = FastAPI()
        app.include_router(create_openai_router(context))
        server = uvicorn.Server(uvicorn.Config(app, loop='asyncio', http=protocol, lifespan='off', ws='none',
                                               log_config=None, log_level='info'))
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
            thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 3
                while not server.started:
                    assert thread.is_alive() and time.monotonic() < deadline
                    await asyncio.sleep(0.01)
                async with monitoring_server(monitor, draining=threading.Event(), host='127.0.0.1',
                                             port=0, enable_metrics=False) as monitoring_port:
                    get(port)
                    assert output.entered.wait(1)
                    get(monitoring_port)
                    for _ in range(handler.capacity + 10):
                        access.info('%s - "%s %s HTTP/%s" %d', 'local', 'GET', '/health', '1.1', 200)
                    assert handler.dropped_records > 0
                    get(port)
                    get(monitoring_port)
                    assert not output.release.is_set()
            finally:
                server.should_exit = True
                thread.join(timeout=2)
                assert not thread.is_alive()
    try:
        asyncio.run(run())
    finally:
        output.release.set()
        for logger in loggers[:2]:
            finish(logger.handlers[0])
