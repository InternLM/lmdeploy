# Copyright (c) OpenMMLab. All rights reserved.
import io
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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


@pytest.fixture
def file_logger(monkeypatch, tmp_path):
    from lmdeploy import utils

    logger = logging.getLogger('test_async_file')
    monkeypatch.setattr(utils, 'logger_initialized', utils.logger_initialized.copy())
    for field in ('handlers', 'level', 'propagate', 'disabled'):
        monkeypatch.setattr(logger, field, [] if field == 'handlers' else getattr(logger, field))
    path = tmp_path / 'logs' / 'server.log'
    monkeypatch.setenv('LMDEPLOY_LOG_FILE', str(path))
    handlers = []

    def create_logger(**kwargs):
        utils.get_logger(logger.name, **kwargs)
        # Retain the handlers we created: pytest/plugins may replace the
        # logger's handler list or attach their own before fixture teardown.
        handlers.extend(handler for handler in logger.handlers if isinstance(handler, AsyncLogHandler))
        return logger, handlers

    yield create_logger, path
    # Finish the file writer before the console writer it reports errors to.
    for handler in reversed(handlers):
        finish(handler)


@pytest.mark.parametrize('source', ['argument', 'environment'])
def test_relative_file_path_is_fixed_before_background_open(monkeypatch, tmp_path, file_logger, source):
    create_logger, _ = file_logger
    initial, changed = tmp_path / 'initial', tmp_path / 'changed'
    initial.mkdir()
    changed.mkdir()
    monkeypatch.chdir(initial)
    monkeypatch.setattr(sys, 'stdout', io.StringIO())
    relative = os.path.join('logs', 'server.log')
    if source == 'environment':
        monkeypatch.setenv('LMDEPLOY_LOG_FILE', relative)
    mkdir = os.makedirs
    entered, release = threading.Event(), threading.Event()

    def blocked_mkdir(*args, **kwargs):
        entered.set()
        if not release.wait(10):
            raise TimeoutError('Test did not release file initialization')
        return mkdir(*args, **kwargs)

    monkeypatch.setattr(os, 'makedirs', blocked_mkdir)
    handlers = []
    try:
        kwargs = {'log_file': relative} if source == 'argument' else {}
        logger, handlers = create_logger(log_formatter='%(message)s', **kwargs)
        assert entered.wait(2)
        # Change cwd after initialization returns but before any file I/O.
        monkeypatch.chdir(changed)
        logger.info('queued after changing cwd')
    finally:
        release.set()
        for handler in reversed(handlers):
            finish(handler)
    assert (initial / relative).read_text() == 'queued after changing cwd\n'
    assert not (changed / 'logs').exists()


@pytest.mark.parametrize('failure', ['invalid_directory', 'permission'])
def test_initial_file_open_failure_is_reported_once_and_recovers(monkeypatch, file_logger, failure):
    create_logger, path = file_logger
    handlers = []
    output, errors = BlockingStream(), io.StringIO()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setattr(sys, 'stderr', errors)
    if failure == 'invalid_directory':
        path.parent.write_text('not a directory')
    else:
        original_open = os.open
        allow_open = False

        def denied_open(filename, *args, **kwargs):
            if filename == str(path) and not allow_open:
                raise PermissionError('permission denied for test log file')
            return original_open(filename, *args, **kwargs)

        monkeypatch.setattr(os, 'open', denied_open)
    try:
        logger, handlers = create_logger(log_level=logging.ERROR, log_formatter='%(levelname)s:%(message)s')
        # Detect configuration failures without waiting for an application log.
        assert output.entered.wait(2)
        file_handler = handlers[1]
        logger.error('first failed file record')
        logger.error('second failed file record')
        # The console is still blocked; the file worker must remain usable.
        deadline = time.monotonic() + 2
        while file_handler.failed_records < 2:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        if failure == 'invalid_directory':
            path.parent.unlink()
        else:
            allow_open = True
        logger.error('recovered file record')
        finish(file_handler)
        assert path.read_text() == 'ERROR:recovered file record\n'
        assert not output.release.is_set()
    finally:
        output.release.set()
        for handler in reversed(handlers):
            finish(handler)
    text = output.getvalue()
    assert text.count('Failed to open log file') == 1
    assert repr(str(path)) in text
    assert 'ERROR' in text
    assert errors.getvalue() == ''


@pytest.mark.parametrize('operation', ['makedirs', 'open'])
def test_initial_file_open_cannot_block_logger_creation_logging_or_close(monkeypatch, file_logger, operation):
    create_logger, _ = file_logger
    monkeypatch.setattr(sys, 'stdout', io.StringIO())
    original = getattr(os, operation)
    producer = threading.get_ident()
    entered, release = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        assert threading.get_ident() != producer
        entered.set()
        if not release.wait(10):
            raise TimeoutError('Test did not release file initialization')
        return original(*args, **kwargs)

    monkeypatch.setattr(os, operation, blocked)
    try:
        started = time.monotonic()
        logger, handlers = create_logger()
        assert time.monotonic() - started < 0.5
        assert entered.wait(2)
        started = time.monotonic()
        for _ in range(100):
            logger.info('queued during file initialization')
        for handler in handlers:
            handler.close()
        assert time.monotonic() - started < 0.5
    finally:
        release.set()


def test_api_startup_hint_is_visible_at_default_level_without_blocking(monkeypatch):
    from fastapi import APIRouter

    from lmdeploy import trace
    from lmdeploy.serve.openai import api_server

    output, errors = io.StringIO(), BlockingStream()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setattr(sys, 'stderr', errors)
    for name in ('UVICORN_LOG_LEVEL', 'WEB_CONCURRENCY', 'TM_LOG_LEVEL'):
        monkeypatch.delenv(name, raising=False)
    loggers = [logging.getLogger(name) for name in ('uvicorn', 'uvicorn.access', 'uvicorn.error')]
    for logger in loggers:
        for field in ('handlers', 'level', 'propagate', 'disabled'):
            monkeypatch.setattr(logger, field, getattr(logger, field))
    app_handler = AsyncLogHandler(stream=output)
    monkeypatch.setattr(api_server.logger, 'handlers', [app_handler])
    monkeypatch.setattr(api_server.logger, 'level', api_server.logger.level)
    monkeypatch.setattr(trace, 'ENABLED', False)
    monkeypatch.setattr(api_server, 'resolve_default_gen_config', lambda *args: {})
    monkeypatch.setattr(api_server, 'handle_torchrun', lambda: None)
    monkeypatch.setattr(api_server, 'get_task', lambda *args, **kwargs: (None, Mock()))
    monkeypatch.setattr(api_server, 'set_parsers', lambda *args: None)
    for name in ('create_openai_router', 'create_anthropic_router', 'create_responses_router'):
        monkeypatch.setattr(api_server, name, lambda *args: APIRouter())
    run = Mock()
    monkeypatch.setattr(api_server, 'APIServer', lambda *args, **kwargs: SimpleNamespace(started=True, run=run))
    try:
        api_server.serve('unused', server_name='127.0.0.1', server_port=23333)
        run.assert_called_once()
        assert api_server.logger.level == logging.ERROR
        api_server.logger.info('ordinary info remains hidden')
        assert errors.entered.wait(2)
        assert not errors.release.is_set()
    finally:
        errors.release.set()
        finish(app_handler)
        for logger in loggers[:2]:
            for handler in logger.handlers:
                if isinstance(handler, AsyncLogHandler):
                    finish(handler)
    assert errors.getvalue().count('Please open http://127.0.0.1:23333') == 1
    assert 'INFO' in errors.getvalue()
    assert 'ordinary info remains hidden' not in output.getvalue()


def test_uvicorn_formatting_and_application_handlers_are_preserved(monkeypatch):
    output, errors = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setattr(sys, 'stderr', errors)
    app_logger = logging.getLogger('lmdeploy')
    app_output = io.StringIO()
    app_handler = AsyncLogHandler(stream=app_output)
    monkeypatch.setattr(app_logger, 'handlers', [*app_logger.handlers, app_handler])
    app_handlers = app_logger.handlers[:]
    # Other tests/plugins may have already closed a registered handler.
    # Configuration must preserve those states and keep our fresh sink usable.
    app_closed = [handler._closed for handler in app_handlers]
    loggers = [logging.getLogger(name) for name in ('uvicorn', 'uvicorn.access', 'uvicorn.error')]
    for logger in loggers:
        for field in ('handlers', 'level', 'propagate', 'disabled'):
            monkeypatch.setattr(logger, field, getattr(logger, field))
    try:
        configure_uvicorn_logging()
        import uvicorn
        uvicorn.Config(lambda: None, log_config=None, log_level='info')
        logging.getLogger('uvicorn.access').info('%s - "%s %s HTTP/%s" %d',
                                               '127.0.0.1:1234', 'GET', '/health', '1.1', 200)
        logging.getLogger('uvicorn.error').error('server error')
        assert app_logger.handlers == app_handlers
        assert [handler._closed for handler in app_handlers] == app_closed
        app_handler.handle(record('application logging still works'))
    finally:
        finish(app_handler)
        for logger in loggers[:2]:
            for handler in logger.handlers:
                if isinstance(handler, AsyncLogHandler):
                    finish(handler)
    assert 'GET /health HTTP/1.1' in output.getvalue()
    assert '200 OK' in output.getvalue()
    assert 'server error' in errors.getvalue()
    assert app_output.getvalue() == 'application logging still works\n'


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
