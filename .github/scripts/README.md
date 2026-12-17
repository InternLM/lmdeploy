# A100 PR E2E runners

GitHub Actions schedules one `pr_ete_test` job per PR on the `linux-a100-pr-4gpu` label. Each runner exposes a separate group of four GPUs inside its job container. A run-specific `RUN_ID` keeps generated test logs separate.

The current TP1 and TP2 tests exercise at most two of the four assigned GPUs per job. The remaining devices allow for larger test layouts. The unit-test runners share physical GPUs 2 and 3, so their unit-test jobs run in sequence and share the first PR runner's pool.

The GitHub job timeout includes time spent waiting for a pool. Once Actions assigns a job, it keeps that runner through container initialization. PR jobs wait up to 120 minutes for their GPU pool and have a 270-minute job timeout.

Install `a100_gpu_docker.py` in a root-managed directory on the runner host. Place a symlink named `docker` in `bin/<runner-name>/` pointing to the script. Prepend that directory to the runner service's PATH and restart the service once its current job has finished.

Keep `runners.json` next to the script and key its entries by runner name. Before adding the Runner labels, create the `locks/` directory and an empty file named `locks/<pool>` for each GPU pool. Give the runner service read access to the configuration and read and write access to its lock file.

| Field                 | Value                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------ |
| `devices`             | Four GPU UUIDs for the pool. Shared runners use the same UUIDs, and separate pools use disjoint UUIDs. |
| `pool`                | Name of the lock file for this GPU group. Runners with overlapping jobs must use the same pool.        |
| `role`                | `unit` for a runner that also handles the existing two-GPU unit test, or `pr` for a PR-only runner.    |
| `legacy_workdirs`     | Absolute host workspace mount paths for earlier jobs sharing the pool.                                 |
| `allow_legacy_pr_all` | Optional transition setting for the dedicated legacy PR runner, which addresses host GPUs 6 and 7.     |

```json
{
  "a100-unit-and-pr": {
    "role": "unit",
    "pool": "gpu-0-to-3",
    "devices": ["GPU-uuid0", "GPU-uuid1", "GPU-uuid2", "GPU-uuid3"],
    "legacy_workdirs": ["/path/to/runners/a100-unit-and-pr/_work"]
  },
  "a100-pr": {
    "role": "pr",
    "pool": "gpu-4-to-7",
    "devices": ["GPU-uuid4", "GPU-uuid5", "GPU-uuid6", "GPU-uuid7"]
  }
}
```

Apply the `linux-a100-pr-4gpu` label only after confirming that the runner's job container sees exactly four devices. Unit-test runners sharing a pool must load the same script so their jobs using GPUs 2 and 3 wait for that pool.

The wrapper assigns the GPU group at container creation and acquires the pool at container startup. Running, restarting, and paused containers hold their pool. Use the legacy setting on the dedicated runner while it serves the original `linux-a100-pr` workflow. Its GPU jobs hold the upper pool during the transition. Remove the setting and the old label together after the legacy jobs have drained.
