# A100 PR E2E runners

GitHub Actions schedules one `pr_ete_test` job per PR on the `linux-a100-pr-4gpu` label. Each runner exposes a separate group of four GPUs inside its job container. A run-specific `RUN_ID` keeps generated test logs separate.

Install `a100_gpu_docker.py` in a root-managed directory on the runner host. Place a symlink named `docker` in `bin/<runner-name>/` pointing to the script. Prepend that directory to the runner service's PATH and restart the service once its current job has finished.

Keep `runners.json` next to the script and key its entries by runner name. The runner service needs read access to that file and read and write access to each configured `locks/<pool>` file.

| Field             | Value                                                                                                       |
| ----------------- | ----------------------------------------------------------------------------------------------------------- |
| `devices`         | Four GPU UUIDs for a PR runner. The UUIDs must be disjoint between PR runners.                              |
| `pool`            | Name of the lock file for this GPU group. Runners with overlapping jobs must use the same pool.             |
| `role`            | `unit` for a runner that also handles the existing two-GPU unit test, or `pr` for a PR-only runner.         |
| `legacy_workdirs` | Optional runner workspace mount paths to check for active containers started before the lock was installed. |

Apply the `linux-a100-pr-4gpu` label only after confirming that the runner's job container sees exactly four devices. Unit-test runners sharing a pool must load the same script so their jobs using GPUs 2 and 3 wait for that pool.

The wrapper assigns the GPU group at container creation and acquires the pool at container startup. Running, restarting, and paused containers hold their pool.
