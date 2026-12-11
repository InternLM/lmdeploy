# PyTorch PD disaggregation (developer notes)

User-facing deployment, configuration, supported scope, and performance results
are documented in:

- [PD disaggregation with Mooncake](../../../docs/en/advance/pd_disaggregation.md)
- [基于 Mooncake 的 Prefill/Decode 分离](../../../docs/zh_cn/advance/pd_disaggregation.md)

This file only records implementation details for developers working on the
package.

## Layout

- `config.py`, `messages.py`, `schema.py`: engine roles, transfer messages, and
  the execution-schema validation used to reject incompatible peers.
- `conn/`: engine-side ZMQ protocol handlers (`engine_conn.py`, `protocol.py`)
  and the proxy-side HTTP client (`proxy_conn.py`).
- `runtime.py`: `PDWorkerRuntime` registers each worker's cache pools, validates
  the peer layout, and executes native transfers.
- `backend/`: migration backends. `DLSlime` is the CLI default and can use RDMA
  or NVLink; `Mooncake` is the Mooncake TE path and currently fixes the protocol
  to RDMA.
- `paging/pd_coordinator.py` (outside this package): schedules handoffs and
  tracks imported caches.

## Ownership and cleanup

Exports are held by the Prefill scheduler under a claim and lease until every
destination rank reports completion or the lease expires. A Decode admission
failure calls `revoke_unclaimed`, which reclaims an unclaimed export without
cancelling another reader. Transfers with unknown completion retain their
buffers instead of returning them to the pool; shutdown drains native I/O with a
bounded timeout.

## Tests

- `tests/pytorch/disagg/`: protocol, planning, state validation, async
  migration, and control-channel tests.
- `tests/pytorch/paging/test_pd_coordinator.py`, `test_pd_replay.py`,
  `test_pd_multimodal_recompute.py`: coordinator and replay behavior.
- `tests/pytorch/engine/test_pd_failure_recovery.py`, `test_pd_shutdown.py`:
  failure and shutdown paths.
