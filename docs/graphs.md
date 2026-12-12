# Compose a decision graph

[Editable starter](../src/robochord/starter/agent.py) · [Graph API](../src/robochord/graph.py) · [Complete experiment](../examples/lab.py) · [中文](quickstart.zh-CN.md)

A graph answers one question at a time. Given the current observation, which computations should run before the next action? Each node may call models, read or update memory, choose another node, or emit a sequence of actions. The runner still owns the simulator and checks every action. Use a [local harness](#replace-the-whole-harness) if you need your own scheduler.

## Start with a working project

In any directory after installing RoboChord, run the following commands.

```bash
robochord init my-agent
cd my-agent
python agent.py
```

The command creates a new folder containing an editable model, graph node, evaluation function and YAML workflow. It refuses to overwrite an existing directory. The default project needs no network, model weights, renderer or optional package.

In `runs/first/seed-7.html`, select **D1**. The graph inspects the gripper, asks a policy for a color and converts the reply to a pick action. **D2** reads the color already in the gripper and places the block. Change `min` to `max` in `agent.py` and run `python agent.py --out runs/reverse`. The first block changes, even though the number of model calls and time spent holding a block stay the same.

## A data-only graph

This smaller [sorting recipe](../configs/graph.yaml) uses the bundled policy directly. Run it from the repository with `robochord workflow configs/graph.yaml --out runs/graph`.

```yaml
models:
  picker: {provider: demo}
harness:
  type: graph
  start: inspect
  max_hops: 2
  nodes:
    inspect: {type: branch, field: held, equals: null, then: choose, otherwise: release}
    choose: {type: propose, model: picker}
    release: {type: act, action: place, from_state: {bin: held}}
environment: {backend: tabletop}
evaluation: {seed: 7, max_steps: 6, max_calls: 3, metrics: [calls_per_step]}
```

Each decision begins at `start`. An action sequence ends that decision. After the runner executes the sequence or the episode stops, consumed steps appear in the recording. Returning several actions delays the next observation seen by the graph. Return one action to branch on every observation.

| Node type | Behavior |
| --- | --- |
| `branch` | Read a top-level observation `field`. Follow `then` if its type and value match `equals`, otherwise follow `otherwise`. Missing fields raise an error. |
| `act` | Emit one named `action`. Use literal `arguments`, `from_state` mapping argument names to top-level observation fields, or both with disjoint keys. |
| `propose` | Call a named `model` with optional `instruction` and `chunk` (default 1). A terminal proposal must return a valid sequence of actions within the horizon. With both `save_as` and `next` it stores the raw reply in scratch and continues. |
| `delegate` | Ask a tool-calling `model` for one `delegate(instruction)`. Store the instruction in `scratch["subgoal"]`, then follow `next`. Later declarative model nodes see it as their task for this decision. |
| `local` | Resolve `name` through a trusted Python factory. A callback takes `GraphContext` and returns a node name or actions. Dynamic choices are checked at runtime. |

Use `models: {}` for a rule-only graph. Model aliases and node names start with a letter or underscore and can include ASCII letters, digits, underscores, dots and hyphens, up to 64 characters. Names are recorded. Choose descriptive, non-sensitive aliases. The graph accepts [HTTP](providers.md) and [VLA](vla.md) adapters in compatible roles. A local node can parse a text reply or transform a custom data structure stored by a previous node.

## Express your own control flow in Python

```python
from robochord import Action, Agent, GraphContext, GraphHarness, ModelRouter, Request
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


def inspect(ctx: GraphContext) -> str:
    if ctx.turn.observation.state["held"] is None:
        return "choose"
    return "release"


def choose(ctx: GraphContext) -> list[Action]:
    actions = ctx.ask("picker", Request(ctx.turn))
    ctx.memory.setdefault("order", []).append(actions[0].arguments["block"])
    return actions


def release(ctx: GraphContext) -> list[Action]:
    return [Action("place", {"bin": ctx.turn.observation.state["held"]})]


loop = GraphHarness(
    {"inspect": inspect, "choose": choose, "release": release}, start="inspect", max_hops=2
)
with Agent(ModelRouter({"picker": DemoPolicy()}), loop, Tabletop()) as agent:
    episode = agent.run(Tabletop.task, seed=7, max_steps=6, max_calls=3)

assert episode.decisions[0].path == ("inspect", "choose")
assert episode.decisions[0].calls == ("picker",)
assert episode.decisions[1].calls == ()
assert len(loop.memory["order"]) == 3
```

`ctx.turn` contains the current task, observation, tools, executed action history and remaining step budget. `ctx.ask(alias, request)` sends a private copy to the selected model. Use it to keep all model calls under the same budget. Direct calls to a model outside the supplied interface bypass accounting.

| Lifetime | Where to put data |
| --- | --- |
| One decision | `ctx.scratch` for candidates, a critique, predicted states or parsed replies |
| One episode | `ctx.memory` for a remembered goal, prior decisions or a task map |
| Between experiments | Save explicit outputs using `Episode.save`, `Episode.report` and [custom metrics](evaluation.md) |

A callback can return its own name to retry, or route to any other registered node. `max_hops` defaults to 32 node visits per decision, including the terminal node. A cycle exhausting this limit raises `ContractError` before stepping. `max_calls` counts model requests across the episode, and `max_steps` counts executed environment actions. A failed run preserves its path in `agent.last_episode`. Ordinary private memory and raw intermediate replies are excluded from the trace. Any information copied into actions, model labels or observations may appear in recordings.

## Replace the whole harness

Use `harness: {type: local, name: my_loop}` with a zero-argument factory `{"my_loop": MyHarness}`. Implement `decide(turn, model)` and return validated native or [embodiment-level](embodiment.md) actions. With one top-level `model` the harness gets the ordinary metered adapter. With `models` it gets a metered router. Choose a member with `model.propose(Request(turn, role="alias"))`. You can also implement `Harness` entirely in Python and pass it to `Agent`.

Use `environment: {backend: local, name: my_sim}` to register your own simulator factory. Implement `tools`, `reset(*, seed)`, `step(action)` and `close()`, plus a default `task` or a top-level task instruction. For local backends, the factory configures the actual camera. `rgb: true` declares that the factory provides images. A workflow reuses one simulator across seeds, resets the embodiment, and creates fresh models and harnesses. Model weights can be shared through the factory if the caller manages any mutable episode state.

YAML stores names and values only. Pass all factories explicitly to `build_agent` or `run_workflow`. The CLI can check a recipe with named bindings offline. To run it, use the accompanying Python entry point. Keep credentials out of all configuration files.

## All six choices in one experiment

Run `python examples/lab.py --out runs/lab`. The [Python code](../examples/lab.py) and [workflow](../configs/lab.yaml) demonstrate a custom simulation without SDK edits. The carriage sees a marker only on reset. It has to remember that observation while its encoder counts in the opposite direction from the task coordinates.

```mermaid
flowchart LR
    A{Marker visible?} -->|Yes| B[Remember goal]
    A -->|No| C[Long stride]
    B --> C
    C --> D[Short stride]
    D --> E[Predict both next positions]
    E --> F[Choose closest to remembered goal]
    F --> G[Reverse motor sign]
    G --> H[Simulated rail]
    H -->|Next observation| A
```

1. **Models.** Two candidate policies return individual actions. A small analytical dynamics model returns predicted positions.
2. **Architecture.** The graph branches on visibility, keeps the target in memory, and compares two predictions.
3. **Harness.** A second run replaces the graph with a single policy call per decision. The registry, task, simulator and seeds stay fixed.
4. **Embodiment.** `ReverseMotor` translates a positive task displacement to a negative motor increment.
5. **Simulator.** `Rail` implements reset, partial observation and termination in Python.
6. **Evaluation.** `motor_travel` reads the executed motor commands. `calls_per_step` measures inference use.

Compare `lookahead/seed-7.html` and `single/seed-7.html`. Both move seven units. Lookahead makes twelve model calls across four steps. The direct policy makes seven calls across seven steps. The design choice depends on which resource the experiment values. The toy dynamics and policies are deterministic local functions. They demonstrate how to connect components and inspect the tradeoff.
