# Copyright (c) OpenMMLab. All rights reserved.
"""Best-effort logging: output I/O must never hold up a serving thread."""
import copy
import io
import logging
import os
import queue
import sys
import threading


class AsyncLogHandler(logging.Handler):
    """Own a bounded queue and a daemon writer for one output destination.

    Producers format records into immutable strings, but never write, flush, open files, or wait for queue space.
    Records are dropped on overflow or output failure, including ERROR records. Close does not join the writer; queued
    records may be lost at process exit.

    The writer uses a private descriptor instead of stdout/stderr's buffered objects. Otherwise a blocked daemon writer
    can hold their buffer locks and hang (or abort) Python's final stream flush during interpreter shutdown.
    """

    def __init__(self, stream=None, filename=None, mode='a', capacity=8192, error_handler=None):
        if capacity <= 0:
            raise ValueError('Log queue capacity must be positive')
        if mode not in ('a', 'w', 'x'):
            raise ValueError('Log file mode must be a, w, or x')
        super().__init__()
        self.stream = stream if stream is not None else sys.stdout
        # Like FileHandler, keep the initialization directory if cwd changes
        # before the writer opens the file (or retries a failed open).
        self.filename = os.path.abspath(os.path.expanduser(filename)) if filename is not None else None
        self.mode = mode
        self.capacity = capacity
        self.dropped_records = 0
        self.failed_records = 0
        self._queue = queue.Queue(maxsize=capacity)
        self._thread = None
        self._fd = None
        # Initial file-open errors go only to this asynchronous console sink,
        # never back through the logger (which would enqueue them to this file).
        self._error_handler = error_handler

    def start(self):
        """Start the writer without waiting for file initialization or
        output."""
        with self.lock:
            if not self._closed and self._thread is None:
                thread = threading.Thread(target=self._run, name='lmdeploy-log-writer', daemon=True)
                thread.start()
                self._thread = thread

    def _at_fork_reinit(self):
        super()._at_fork_reinit()
        # Neither the writer thread nor queue locks survive fork. Keep the
        # inherited descriptor, including its file position, for the new writer.
        self._queue = queue.Queue(maxsize=self.capacity)
        self._thread = None

    def handle(self, record):
        try:
            if self.filter(record):
                self.emit(record)
                return True
        except Exception:
            self.dropped_records += 1
        return False

    def emit(self, record):
        try:
            # Avoid formatting work when the output is already saturated.
            if self._closed or self._queue.full():
                self.dropped_records += 1
                return
            # Snapshot the entire formatted line before returning to the caller:
            # args, extra fields, and exception objects can all change later.
            # Keep the original record intact for other handlers, and let
            # Uvicorn's AccessFormatter consume its args before queuing text.
            message = self.format(copy.copy(record)) + '\n'
            # Only enqueue and lazy startup are serialized. Neither formatting
            # nor the writer's I/O holds this lock, so contention need not drop
            # a record or wait for a slow output destination.
            with self.lock:
                if self._closed:
                    self.dropped_records += 1
                    return
                self._queue.put_nowait(message)
                if self._thread is None:
                    self.start()
        except Exception:
            # Never use logging.handleError(): it can synchronously write stderr.
            self.dropped_records += 1

    def _open(self):
        if self.filename is not None:
            directory = os.path.dirname(self.filename)
            if directory:
                os.makedirs(directory, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT
            flags |= {'a': os.O_APPEND, 'w': os.O_TRUNC, 'x': os.O_EXCL}[self.mode]
            self._fd = os.open(self.filename, flags, 0o666)
        else:
            try:
                self._fd = os.dup(self.stream.fileno())
            except (AttributeError, io.UnsupportedOperation):
                # In-memory streams used by notebooks and tests have no fd.
                self._fd = -1

    def _write(self, message):
        if self._fd is None:
            self._open()
        if self._fd == -1:
            self.stream.write(message)
            self.stream.flush()
        else:
            encoding = getattr(self.stream, 'encoding', None) or 'utf-8'
            data = memoryview(message.encode(encoding, errors='backslashreplace'))
            while data:
                written = os.write(self._fd, data)
                if written <= 0:
                    raise OSError('Log output made no progress')
                data = data[written:]

    def _run(self):
        try:
            if self.filename is not None and self._fd is None:
                try:
                    self._open()
                except Exception as exc:
                    if self._error_handler is not None:
                        self._error_handler.handle(logging.LogRecord(
                            'lmdeploy', logging.ERROR, __file__, 0,
                            'Failed to open log file %r: %s. File logging will retry on subsequent records.',
                            (self.filename, str(exc)), None))
            while True:
                try:
                    # A put wakes get immediately; this timeout only lets an
                    # idle writer notice close(). It is not a flush interval.
                    message = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if self._closed:
                        return
                    continue
                try:
                    self._write(message)
                except Exception:
                    self.failed_records += 1
                finally:
                    self._queue.task_done()
                    del message
        finally:
            # Only the writer closes its fd: even close() may block on a remote
            # filesystem. No synchronous sink handler is registered with logging.
            if self._fd is not None and self._fd >= 0:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None


def configure_uvicorn_logging():
    """Install asynchronous Uvicorn sinks shared by API and monitoring servers.

    Use Config(log_config=None) afterwards. dictConfig would close all existing handlers, including LMDeploy's
    independently owned application log handlers.
    """
    from uvicorn.logging import AccessFormatter, DefaultFormatter

    for name, stream, formatter in (
        ('uvicorn', sys.stderr, DefaultFormatter(fmt='%(levelprefix)s %(message)s')),
        ('uvicorn.access', sys.stdout,
         AccessFormatter(fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s')),
    ):
        logger = logging.getLogger(name)
        for handler in logger.handlers:
            if isinstance(handler, AsyncLogHandler):
                handler.close()
        handler = AsyncLogHandler(stream=stream)
        handler.setFormatter(formatter)
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.disabled = False
    error_logger = logging.getLogger('uvicorn.error')
    error_logger.handlers = []
    error_logger.propagate = True
    error_logger.disabled = False
