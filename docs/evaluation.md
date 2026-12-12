# Evaluate behavior on your own terms

Use a metric to answer a question about a recorded episode. For example, how long does a gripper carry an object, how often does a policy request inference, or when does the controller first reach a target? The metric can inspect actions, model decisions, images if recorded, and observations before and after each step.

## Compare two harnesses

The following example runs without a simulator installation or model service. The custom metric counts steps ending with a block in the gripper. It checks the task's state schema before measuring.

```python
from robochord import Agent, Chunked, Episode, Stepwise, compare
from robochord.envs import Tabletop
from robochord.evaluation import BUILTIN_METRICS
from robochord.models import DemoPolicy


def holding_steps(episode: Episode) -> int | None:
    if "held" not in episode.initial.state:
        return None
    return sum(step.observation.state["held"] is not None for step in episode.steps)


metrics = {
    "holding_steps": holding_steps,
    "calls_per_step": BUILTIN_METRICS["calls_per_step"],
}
result = compare(
    Tabletop.task,
    {
        "stepwise": lambda: Agent(DemoPolicy(), Stepwise(), Tabletop()),
        "chunked": lambda: Agent(DemoPolicy(), Chunked(3), Tabletop()),
    },
    seeds=[2, 7],
    metrics=metrics,
    output="runs/metrics",
)
for case in result.summary():
    print(case["case"], case["metrics"])
```

Both cases spend three steps holding a block. The stepwise case issues six model calls over six steps. The chunked case issues two over six steps. The paired difference in calls per step is approximately −0.667. See [matched comparisons](experiments.md) for details about initial observations and seeds.

## Score saved traces offline

To calculate built-in metrics on the command line, list the traces before `--metrics`. Omit that flag to compute every built-in measurement. The command prints each episode's scores and an aggregate table as JSON. It leaves the files untouched.

```bash
robochord score runs/metrics/case-01-seed-7.json runs/metrics/case-02-seed-7.json --metrics calls_per_step action_switches
```

After running the example above, load a trace and add a measurement without calling the model or starting the simulator again.

```python
from dataclasses import replace

from robochord import Episode
from robochord.evaluation import BUILTIN_METRICS, evaluate

trace = Episode.load("runs/metrics/case-02-seed-7.json")
extra = evaluate(trace, {"action_switches": BUILTIN_METRICS["action_switches"]})
rescored = replace(trace, metrics={**(trace.metrics or {}), **extra})
rescored.save("runs/rescored.json", images=True)
rescored.report("runs/rescored.html")
```

The new score is 5 because the task alternates picking and placing over six actions. The original recording remains unchanged. A trace contains only the observations that were saved. Return `None` when a required camera frame or state field is missing.

## Metric contract

- Each binding maps a unique, printable name to a trusted Python function. Names can contain internal spaces and Unicode characters. Trim surrounding whitespace.
- A function receives its own deep copy of one `Episode`. Return a finite Python `int`, `float` or `None`. Convert tensor or array scalars before returning. Use an explicit numeric encoding for booleans if appropriate.
- A missing measurement is `None` in Python and `null` in JSON. Zero counts as an observed value. Check `episode.stop` if a budget stop or partial trace should be excluded.
- `evaluate` returns a new score dictionary. It leaves the input episode and any existing scores untouched. The comparison runner saves scores under `summary.metrics` in each trace. If scoring raises, the comparison stops and retains the raw trace when an output directory was supplied.
- `summarize_metrics(rows)` groups values under each row's `metrics` key. For each metric, `count` gives the number of available scores and `mean` their arithmetic mean, or `None` when none are available.
- A comparison also reports `paired` and `delta` for each metric. It subtracts the baseline score from the case score for each seed with both values, then averages the differences. When there are no matched values, `paired` is zero and `delta` is `None`. Each researcher chooses which direction is preferable.

## Built-in measurements

| Name | Definition | Missing when |
| --- | --- | --- |
| `action_switches` | Count of adjacent executed actions whose tool names differ. Arguments are ignored. | Never. Fewer than two steps give zero. |
| `inference_fraction` | Fraction of recorded decisions issuing at least one model request. Includes a final decision stopped by the call budget. | No decisions |
| `first_positive_step` | One-based index of the first executed step with reward strictly greater than zero | No positive reward |
| `calls_per_step` | Total model calls divided by executed environment steps. Multiple requests in one decision can make this greater than one. | No steps |

For continuous control using a single `control` tool, `action_switches` stays at zero even when actuator values change. To measure motion, choose coordinates and units appropriate to the robot and calculate changes in those values.

Select built-ins in a [workflow](workflows.md) using the `evaluation` section.

```yaml
evaluation:
  seeds: [2, 7]
  max_steps: 10
  metrics: [calls_per_step, first_positive_step]
```

To select `holding_steps` in YAML, add its name to that list and pass `metrics={"holding_steps": holding_steps}` to `run_workflow` in Python. Use names distinct from the built-ins. The list selects the functions to run. If omitted, the workflow runs all custom functions supplied by the caller. Each trace includes its scores and `summary.json` reports the count and mean across seeds.
