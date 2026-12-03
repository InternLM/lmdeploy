# Copyright (c) OpenMMLab. All rights reserved.
"""Ownership of compact Store checkpoints across the ranks of a local
service."""
from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from multiprocessing.util import Finalize
from pathlib import Path
from typing import TYPE_CHECKING

from lmdeploy.pytorch import envs

if TYPE_CHECKING:
    from lmdeploy.messages import KVTransferConfig

logger = logging.getLogger('lmdeploy')

# mooncake::ErrorCode::OBJECT_NOT_FOUND (mooncake-store/include/types.h).
_OBJECT_NOT_FOUND = -704

_SCHEMA = """
CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, committed INTEGER DEFAULT 0, reader BLOB,
                    grid_step INTEGER DEFAULT 0);
CREATE UNIQUE INDEX current_turn ON turns(session) WHERE committed = 1;
CREATE INDEX reader_hash ON turns(reader);
CREATE TABLE claims (turn INTEGER REFERENCES turns(id) ON DELETE CASCADE, hash BLOB, position INTEGER,
                     endpoint INTEGER, PRIMARY KEY(turn, hash));
CREATE TABLE saves (turn INTEGER REFERENCES turns(id) ON DELETE CASCADE, save_id INTEGER, position INTEGER,
                    hash BLOB, is_grid INTEGER, PRIMARY KEY(turn, save_id));
CREATE INDEX save_hash ON saves(hash);
CREATE INDEX claim_hash ON claims(hash);
CREATE TABLE objects (key TEXT PRIMARY KEY, hash BLOB, io INTEGER DEFAULT 0, present INTEGER DEFAULT 0,
                      protected INTEGER DEFAULT 0, eligible REAL DEFAULT 0);
CREATE INDEX object_hash ON objects(hash);
CREATE INDEX collectible ON objects(protected, io, present, eligible);
"""


def prepare_registry(config: KVTransferConfig | None, num_nodes: int = 1) -> None:
    """Create a private ledger once, before copying the config to DP
    frontends/workers."""
    if config is None or config.kv_connector != 'MooncakeStoreConnector':
        return
    keep = envs.store_checkpoint_keep
    if keep < -1:
        raise ValueError('LMDEPLOY_STORE_CHECKPOINT_KEEP must be -1 or a nonnegative grid point count')
    if keep <= 0 or envs.store_checkpoint_interval <= 0:
        return
    if config.kv_role != 'kv_both':
        raise ValueError('Rolling Mooncake checkpoint ownership requires kv_role="kv_both" in one service')
    if num_nodes != 1:
        raise ValueError('Rolling Mooncake checkpoint ownership requires a single-node service')
    if config._rolling_store_db is None:
        directory = tempfile.mkdtemp(prefix='lmdeploy-rolling-')
        Finalize(None, shutil.rmtree, args=(directory,), kwargs={'ignore_errors': True}, exitpriority=-10)
        path = Path(directory) / 'claims.sqlite'
        db = sqlite3.connect(path)
        try:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript(_SCHEMA)
        finally:
            db.close()
        config._rolling_store_db = str(path)


class RollingRegistry:
    """Serialize ownership changes and non-forced removal in one Store
    namespace."""

    def __init__(self, path: str):
        self._uri = Path(path).as_uri() + '?mode=rw'
        self._local = threading.local()
        self.namespace = Path(path).parent.name

    @contextmanager
    def _transaction(self):
        db = getattr(self._local, 'db', None)
        if db is None or self._local.pid != os.getpid():
            db = sqlite3.connect(self._uri, uri=True, timeout=30, isolation_level=None)
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA synchronous=NORMAL')
            self._local.db = db
            self._local.pid = os.getpid()
        with db:
            db.execute('BEGIN IMMEDIATE')
            yield db

    def begin(self, session: str | None, hashes: dict[int, bytes], endpoint: int | None = None) -> int:
        """Claim the candidate prefix hashes and return the new turn ID."""
        with self._transaction() as db:
            turn = db.execute('INSERT INTO turns(session) VALUES (?)', (session,)).lastrowid
            db.executemany('INSERT INTO claims(turn, hash, position, endpoint) VALUES (?, ?, ?, ?)',
                           [(turn, h, step, step == endpoint) for step, h in hashes.items()])
            return turn

    def finish(self, turn: int, success: bool) -> None:
        """Commit a successful current turn or discard the abandoned claims."""
        with self._transaction() as db:
            row = db.execute('SELECT session, committed FROM turns WHERE id=?', (turn,)).fetchone()
            if row is None or row[1]:
                return
            session = row[0]
            if success and session is None:
                db.execute('UPDATE turns SET committed=1, reader=NULL WHERE id=?', (turn,))
                self._release_anonymous(db, turn)
                return
            if success and session:
                current = db.execute('SELECT id FROM turns WHERE session=? AND committed=1', (session,)).fetchone()
                if not current or current[0] < turn:
                    if current:
                        db.execute('DELETE FROM turns WHERE id=?', current)
                    db.execute('UPDATE turns SET committed=1, reader=NULL WHERE id=?', (turn,))
                    return
            db.execute('DELETE FROM turns WHERE id=?', (turn,))

    @staticmethod
    def _release_anonymous(db, turn):
        # Across HTTP requests only a named conversation has a successor.
        # Leave exactly the final anonymous window to native Store eviction.
        if db.execute('SELECT 1 FROM turns WHERE id=? AND committed=1 AND session IS NULL '
                      'AND NOT EXISTS (SELECT 1 FROM saves WHERE turn=?)', (turn, turn)).fetchone():
            db.execute('UPDATE objects SET protected=1 WHERE hash IN (SELECT hash FROM claims WHERE turn=?)', (turn,))
            db.execute('DELETE FROM turns WHERE id=?', (turn,))

    def stage_saves(self, entries: list[tuple[int, int, int, bytes, bool]]) -> None:
        """Hold provisional keys until all workers report a terminal result."""
        with self._transaction() as db:
            db.executemany('INSERT INTO saves(turn, save_id, position, hash, is_grid) VALUES (?, ?, ?, ?, ?)', entries)

    def finish_save(self, turn: int, save_id: int, success: bool, interval: int, keep: int) -> None:
        """Release a completed save and advance the window on a successful grid
        PUT."""
        with self._transaction() as db:
            row = db.execute('SELECT position, hash, is_grid FROM saves WHERE turn=? AND save_id=?',
                             (turn, save_id)).fetchone()
            if row is None:  # Cancelled or superseded while the Store write was in flight.
                return
            step, digest, is_grid = row
            if success and is_grid:
                db.execute('UPDATE turns SET grid_step=max(grid_step, ?) WHERE id=?', (step, turn))
                latest, = db.execute('SELECT grid_step FROM turns WHERE id=?', (turn,)).fetchone()
                cutoff = latest - min(keep, latest // interval) * interval
                if step > cutoff:
                    db.execute('INSERT OR IGNORE INTO claims(turn, hash, position, endpoint) VALUES (?, ?, ?, 0)',
                               (turn, digest, step))
                db.execute('DELETE FROM claims WHERE turn=? AND endpoint=0 AND position<=?', (turn, cutoff))
            db.execute('DELETE FROM saves WHERE turn=? AND save_id=?', (turn, save_id))
            self._release_anonymous(db, turn)

    def reserve_lookup(self, keys: list[str]) -> bool:
        """Delay reclamation if every state shard at the boundary is
        available."""
        # Existence was checked outside this transaction. GC may have removed a
        # shard meanwhile. Only offer a boundary if all returned shards can be held.
        until = time.monotonic() + 60
        with self._transaction() as db:
            updated = db.executemany('UPDATE objects SET eligible=max(eligible, ?) '
                                     'WHERE key=? AND (present=1 OR io>0)', [(until, key) for key in keys])
            return updated.rowcount == len(keys)

    def bind_read(self, turn: int, digest: bytes) -> None:
        """Protect the selected prefix hash while the turn holds its reader
        claim."""
        with self._transaction() as db:
            db.execute('UPDATE turns SET reader=? WHERE id=?', (digest, turn))

    def transfer(self, digest: bytes, key: str, action: Callable[[], bool]) -> bool:
        """Pin a Store key for the duration of its transfer and record
        success."""
        # Pin the actual TP shard. A prefix claim protects every shard of the same hash.
        with self._transaction() as db:
            db.execute('INSERT INTO objects(key, hash, io) VALUES (?, ?, 1) '
                       'ON CONFLICT(key) DO UPDATE SET io=io+1', (key, digest))
        success = False
        try:
            success = action()
            return success
        finally:
            with self._transaction() as db:
                db.execute('UPDATE objects SET io=io-1, present=max(present, ?) WHERE key=?', (int(success), key))
                db.execute('DELETE FROM objects WHERE key=? AND present=0 AND io=0', (key,))

    def sweep(self, store) -> None:
        """Remove eligible unclaimed objects and defer keys still leased by the
        Store."""
        with self._transaction() as db:
            now = time.monotonic()
            rows = db.execute('SELECT key FROM objects AS o WHERE protected=0 AND io=0 AND present=1 AND eligible<=? '
                              'AND NOT EXISTS (SELECT 1 FROM claims WHERE hash=o.hash) '
                              'AND NOT EXISTS (SELECT 1 FROM saves WHERE hash=o.hash) '
                              'AND NOT EXISTS (SELECT 1 FROM turns WHERE reader=o.hash) LIMIT 32', (now,)).fetchall()
            keys = [key for key, in rows]
            if not keys:
                return
            codes = store.batch_remove(keys, False)
            gone = []
            retry = []
            for key, code in zip(keys, codes, strict=True):
                if code in (0, _OBJECT_NOT_FOUND):
                    gone.append(key)
                else:
                    retry.append((now + 3, key))
            # A positive batch_is_exist grants a fresh native lease on some Store
            # versions. Probing after a refused remove can perpetually renew it.
            db.executemany('UPDATE objects SET eligible=? WHERE key=?', retry)
            db.executemany('DELETE FROM objects WHERE key=?', [(key,) for key in gone])

    def forget_evicted(self, store) -> None:
        """Drop ledger entries for protected keys evicted by the Store
        itself."""
        with self._transaction() as db:
            now = time.monotonic()
            rows = db.execute('SELECT key FROM objects WHERE protected=1 AND io=0 AND eligible<=? '
                              'ORDER BY eligible LIMIT 64', (now,)).fetchall()
            if rows:
                keys = [key for key, in rows]
                exists = store.batch_is_exist(keys)
                gone = [row for row, present in zip(rows, exists, strict=True) if present == 0]
                db.executemany('DELETE FROM objects WHERE key=?', gone)
                db.executemany('UPDATE objects SET eligible=? WHERE key=?', [(now + 60, key) for key in keys])

    def collect(self, store, stop: threading.Event) -> None:
        """Reclaim unclaimed keys and reconcile Store evictions until
        stopped."""
        while not stop.wait(.5):
            try:
                self.sweep(store)
                self.forget_evicted(store)
            except Exception:
                logger.exception('Failed to reclaim unreferenced Mooncake checkpoints')
