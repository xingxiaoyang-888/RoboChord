# Six choices in an embodied agent

[简体中文](freedom.zh-CN.md) · [Interface reference](adapters.md) · [Run the experiment](../examples/freedom.py)

Two agents execute exactly the same six actions and each calls a model three times.
One can react to the outcome of every grasp. The other has already committed to
where it will put the block. Inspect the **decision boundaries** to see which is which.

## Reproduce the comparison

Run from the repository root with Python 3.10 or newer. After installation the
experiment runs offline on a CPU with the base SDK.

```bash
python -m pip install -e .
python examples/freedom.py --out runs/freedom
```

Use an empty output directory. The [script](../examples/freedom.py) fixes the task,
seed 7, eight-step budget and eight-call budget. It records a baseline and five
variants as JSON and standalone HTML. The sixth choice, evaluation, happens after
the agents close. `comparison.json` contains the results.

| Run | What changes relative to the baseline | Steps | Decisions | Calls | First mint grasp |
| --- | --- | ---: | ---: | ---: | ---: |
| `baseline` | One model request per step | 6 | 6 | 6 | 1 |
| `model` | Select the last visible block | 6 | 6 | 6 | 5 |
| `architecture` | Route placement to a rule in the graph | 6 | 6 | 3 | 1 |
| `harness` | Commit to pick and place together | 6 | 3 | 3 | 1 |
| `embodiment` | Swap two color channels in sensing and command translation | 6 | 6 | 6 | 1 |
| `simulation` | Make the first grasp miss | 7 | 7 | 7 | 2 |

Open `architecture.html` and `harness.html`. In the first, **D2** reads the held
color and follows `route → release` without inference. In the second, **D1**
issued both commands. Both traces retain the observation after the pick. Only
the first harness used that observation to decide where to place the block.

## Where each choice lives

```mermaid
flowchart LR
    M["1 · Model"] -->|proposal| G["2 · Decision graph"]
    G -->|action plan| H["3 · Harness"]
    H -->|model request| M
    H -->|actions| E["4 · Embodiment"]
    E -->|native command| S["5 · Simulator"]
    S -->|sensors| E
    E -->|observation| H
    H -.-> R[("Episode")]
    S -.-> R
    R --> V["6 · Offline evaluation"]
```

The diagram shows a graph-based harness. A custom harness can implement the routing itself.
The embodiment adapter is optional. Evaluation reads the captured episode after execution.

[`Agent(model, harness, env)`](../src/robochord/runtime.py) connects three
[protocols](../src/robochord/contracts.py). The six choices sit at different
points in that loop.

| Choice | Contract | Try next |
| --- | --- | --- |
| Model | `propose(request)` returns a reply understood by the receiving harness. The experiment uses a list of actions. | Replace `LastBlock` with a [local policy](../examples/policy_adapter.py). |
| Architecture | Graph edges define which component receives which information. Branches can entirely bypass a model call. | Edit the `held` branch in [graph.yaml](../configs/graph.yaml). |
| Harness | `decide(turn, model)` returns a sequence of actions. The harness chooses when to ask, commit and use feedback. | Compare [stepwise](../configs/scene.yaml) with [chunked](../configs/scene-chunked.yaml) in MuJoCo. |
| Embodiment | `tools`, `observe` and `act` map between policy and native conventions. Each public step advances one native step. | Compare `action` with `native_action` in [the robot adapter example](../examples/embodiment.py). |
| Simulation | `reset` and `step` define initial conditions, dynamics and termination. Declare the available `tools` and implement `close`. | Change the surface or robot in a [scene](../assets/README.md). |
| Evaluation | A metric reads an isolated episode copy and returns a finite number or `None`. | [Recompute scores](evaluation.md) from a saved trace. |

The custom metric counts the **first step that leaves the native mint block in
the gripper**, starting at one. In `embodiment.json` the policy calls the block
coral, while the native command names mint. In `simulation.json` the first
command targets mint but leaves the gripper empty. The scorer checks both the
native command and the resulting observation. The [regression test](../tests/test_freedom.py)
verifies the predicted differences against the saved records.

These results concern a symbolic task and deterministic rules. The channel swap
tests interface translation only. When moving to a physics backend, verify action
units, frames, feedback rate and goal semantics. A shared seed alone cannot
establish equivalent dynamics. See [paired comparisons](experiments.md).
