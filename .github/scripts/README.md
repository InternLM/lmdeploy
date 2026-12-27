# A100 PR E2E runners

GitHub Actions schedules one `pr_ete_test` job per PR on the `linux-a100-pr-2gpu` label. Each runner receives a dedicated, disjoint pair of GPUs inside its job container, and GitHub Actions' native queue serializes jobs per runner. A run-specific `RUN_ID` keeps generated test logs separate.

Current PR E2E jobs run TP1 (`-n 2`), TP2 (single worker), and TP2 RESTful server checks sequentially, using at most two GPUs per job. Larger TP4 and TP8 suites stay in the daily, evaluation, and benchmark workflows. On an 8-GPU A100 host, splitting the host into four dedicated two-GPU runners isolates PR E2E jobs from `unit-test` jobs without host-side locking:

- Three `linux-a100-pr-2gpu` runners (for example, GPUs `0,1`, `4,5`, and `6,7`) run PR E2E concurrently.
- One `linux-a100-s2` runner (GPUs `2,3`) runs `unit-test` sequentially through the native GitHub Actions queue.

The wrapper remaps `CUDA_VISIBLE_DEVICES` to container-local `0,1` for `unit` containers so `unit_test.yml` stays compatible with un-rebased PRs. Switching between 3 PR + 1 unit-test and 2 PR + 2 unit-test only requires updating `runners.json` and runner labels. PR jobs use a 180-minute timeout to leave headroom for concurrent builds and the full E2E suite.

Install `a100_gpu_docker.py` in a root-managed directory on the runner host. Place a symlink named `docker` in `bin/<runner-name>/` pointing to the script. Prepend that directory to the runner service's PATH and restart the service once its current job has finished.

Keep `runners.json` next to the script and key its entries by runner name. Give each runner service read access to `runners.json`. On every `docker create`, the wrapper validates the entire file to ensure each runner has two distinct GPU UUIDs and no GPU is assigned to more than one runner. Legacy `pool` and `legacy_workdirs` keys are ignored if still present during upgrades.

| Field                 | Value                                                                                              |
| --------------------- | -------------------------------------------------------------------------------------------------- |
| `devices`             | Two distinct GPU UUIDs dedicated to this runner. GPU sets must be disjoint across all runners.     |
| `role`                | `unit` for a runner handling two-GPU unit tests (and optional PR jobs), or `pr` for a PR runner.   |
| `allow_legacy_pr_all` | Optional transition setting for the dedicated legacy PR runner, which addresses host GPUs 6 and 7. |

```json
{
  "a100-pr-1": {
    "role": "pr",
    "devices": ["GPU-uuid0", "GPU-uuid1"]
  },
  "a100-unit": {
    "role": "unit",
    "devices": ["GPU-uuid2", "GPU-uuid3"]
  },
  "a100-pr-2": {
    "role": "pr",
    "devices": ["GPU-uuid4", "GPU-uuid5"]
  },
  "a100-pr-3": {
    "role": "pr",
    "devices": ["GPU-uuid6", "GPU-uuid7"],
    "allow_legacy_pr_all": true
  }
}
```

Apply the `linux-a100-pr-2gpu` label only after confirming that the runner's job container sees exactly two devices. Keep `allow_legacy_pr_all` enabled only on the dedicated runner on GPUs 6 and 7 while serving the original `linux-a100-pr` workflow, then remove the setting and old label together after legacy jobs drain.
