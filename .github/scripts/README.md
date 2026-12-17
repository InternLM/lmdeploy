# A100 PR E2E runners

GitHub Actions schedules one `pr_ete_test` job per PR on the `linux-a100-pr-2gpu` label. Each runner exposes a disjoint pair of GPUs inside its job container. A run-specific `RUN_ID` keeps generated test logs separate.

Current PR E2E jobs run TP1 (`-n 2`), TP2 (single worker), and TP2 RESTful server checks sequentially, using at most two GPUs per job. Larger TP4 and TP8 suites stay in the daily, evaluation, and benchmark workflows. On an 8-GPU A100 host, splitting the host into four disjoint two-GPU pools isolates PR E2E jobs from `unit-test` jobs without sharing a lock:

- Three `linux-a100-pr-2gpu` runners (for example, GPUs `0,1`, `4,5`, and `6,7`) run PR E2E concurrently.
- One `linux-a100-s2` runner (GPUs `2,3`) runs `unit-test` sequentially through the native GitHub Actions queue.

The wrapper remaps `CUDA_VISIBLE_DEVICES` to container-local `0,1` for `unit` containers (so `unit_test.yml` does not need changes even for un-rebased PRs). Switching between 3 PR + 1 unit-test and 2 PR + 2 unit-test only requires updating `runners.json` and runner labels.

If multiple runners do share a pool, startup follows FIFO order recorded inside `locks/<pool>` (stale entries expire after 120 seconds). PR jobs wait up to 60 minutes for a shared pool and have a 180-minute job timeout to leave room for concurrent builds and the full E2E suite.

Install `a100_gpu_docker.py` in a root-managed directory on the runner host. Place a symlink named `docker` in `bin/<runner-name>/` pointing to the script. Prepend that directory to the runner service's PATH and restart the service once its current job has finished.

Keep `runners.json` next to the script and key its entries by runner name. Before adding the runner labels, create the `locks/` directory and an empty file named `locks/<pool>` for each GPU pool. Give the runner service read access to the configuration and read and write access to its lock file.

| Field                 | Value                                                                                                   |
| --------------------- | ------------------------------------------------------------------------------------------------------- |
| `devices`             | Two distinct GPU UUIDs for the pool. Shared runners use the same UUIDs; separate pools remain disjoint. |
| `pool`                | Lock filename for this GPU pair. Runners sharing GPUs must use the same pool.                           |
| `role`                | `unit` for a runner that handles two-GPU unit tests (and optional PR jobs), or `pr` for a PR runner.    |
| `legacy_workdirs`     | Optional absolute host workspace mount paths for earlier jobs sharing the pool.                         |
| `allow_legacy_pr_all` | Optional transition setting for the dedicated legacy PR runner, which addresses host GPUs 6 and 7.      |

```json
{
  "a100-pr-1": {
    "role": "pr",
    "pool": "gpu-0-to-1",
    "devices": ["GPU-uuid0", "GPU-uuid1"]
  },
  "a100-unit": {
    "role": "unit",
    "pool": "gpu-2-to-3",
    "devices": ["GPU-uuid2", "GPU-uuid3"],
    "legacy_workdirs": ["/path/to/runners/a100-unit/_work"]
  },
  "a100-pr-2": {
    "role": "pr",
    "pool": "gpu-4-to-5",
    "devices": ["GPU-uuid4", "GPU-uuid5"]
  },
  "a100-pr-3": {
    "role": "pr",
    "pool": "gpu-6-to-7",
    "devices": ["GPU-uuid6", "GPU-uuid7"],
    "allow_legacy_pr_all": true
  }
}
```

Apply the `linux-a100-pr-2gpu` label only after confirming that the runner's job container sees exactly two devices. Unit-test runners sharing a pool must load the same script so their jobs wait in FIFO order for that pool.

The wrapper assigns the GPU pair at container creation and acquires the pool at container startup. Running, restarting, and paused containers hold their pool; a container left in `created` does not. Keep `allow_legacy_pr_all` enabled only on the dedicated runner on GPUs 6 and 7 while serving the original `linux-a100-pr` workflow, then remove the setting and old label together after legacy jobs drain.
