# Compare decisions on matched starts

Use the CLI to compare how often the same policy gets feedback. Use Python to change the planner, model or tools.

## A small controlled comparison

```bash
robochord compare tabletop --seeds 2 7 --chunks 1 3 --out runs/sort-pair
robochord replay runs/sort-pair/case-02-seed-7.json --report runs/review.html
```

The output directory must be new or empty. An existing experiment is never silently overwritten. Omit `--out` for aggregate output only. Use `--json` for a machine-readable comparison on stdout.

The first method is the baseline. For each seed the runner builds an independent agent per case, resets it once and compares a SHA-256 digest of the environment label, initial public state and optional JPEG. A mismatch stops the experiment before that case calls the model. Equal initial observations cannot establish equality of hidden simulator state, subsequent randomness or external model versions. Use the same environment build and report model revisions separately.

## Bring your own cases

```python
from robochord import Agent, Chunked, Stepwise, compare
from robochord.envs import Tabletop
from robochord.models import DemoPolicy

cases = {
    "every step": lambda: Agent(DemoPolicy(), Stepwise(), Tabletop()),
    "three actions": lambda: Agent(DemoPolicy(), Chunked(3), Tabletop()),
}
result = compare(Tabletop.task, cases, seeds=range(10), max_steps=10)
for row in result.summary():
    print(row["case"], row["success_rate"], row["mean_calls"])
```

Provide a factory for every case. Each call should create a fresh environment, harness and episode state. You can share read-only model weights across instances. A common `task` tells the proposer what to do. It does not reprogram the environment's goal.

## Read the results

| Field | Interpretation |
| --- | --- |
| `episodes`, `scored` | Total runs and runs with an explicit success label |
| `success_rate` | Fraction of scored runs that succeeded, or `null` if unscored |
| `paired`, `wins`, `losses` | Both cases scored, baseline failed and case succeeded, or baseline succeeded and case failed |
| `mean_calls`, `call_delta` | Mean interface calls and the paired change from baseline. Negative means fewer calls |
| `mean_steps`, `mean_reward` | Executed actions and cumulative environment reward averaged across runs |
| `mean_decision_ms` | Mean per-episode time in harness calls, including proposal and plan checks |
| `initial_sha256` | Fingerprint for the starting observation and environment label in each row |

`comparison.json` includes the baseline, aggregate table, individual results, trace filenames and installed versions of selected packages. Check the per-seed rows for early stops. A small mean call count can also mean an agent ran out of budget.

## Budgets, errors and replay

- `max_steps` bounds executed environment actions. The final proposed chunk must fit. Success, termination and truncation stop execution even midway through a chunk.
- `max_calls` limits `model.propose` calls through the supplied model per episode. A rule that does not request inference may continue. The next over-budget request stops before inference with `call_budget`. Model-internal forward passes, requests made by other clients, and monetary cost are separate.
- The CLI's `--timeout` configures HTTP transport timeouts. It does not interrupt arbitrary Python code. Comparisons can generate up to `cases × seeds × max_calls` interface calls when a limit is set.
- Once a run is initialized, errors in a decision or environment step propagate. `agent.last_episode` retains the valid prefix, attempted call count and a short error category. CLI outputs requested with `--trace` or `--report` are written on such failures. A comparison with `--out` keeps the traces completed so far and stops on the first exception. There is no automatic retry.
- `robochord run --trace` saves states by default. Add `--rgb --save-images` to retain JPEGs for replay. `compare --rgb --out ...` stores the camera frames in each trace. JSON and HTML can contain task text, tool arguments and images. Review them before sharing.
- `Episode.load(...)` validates a version 1 JSON trace and reconstructs an episode without a simulator. Use `episode.report(...)` to inspect it. This replays recorded observations. Physics checkpoints, hidden state and model weights are not part of the file.

## Inspect a failed run

```bash
robochord run tabletop --max-calls 2 --trace runs/limited.json
robochord replay runs/limited.json --report runs/limited.html
```

Open the report and choose **Inspect stop**. The last decision made no call because the limit was already reached. The previous two actions remain available. Normal completion, budget stops and unsuccessful tasks produce summaries. Invalid arguments and contract errors cause a nonzero CLI exit.
