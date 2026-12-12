# Build a System 2/1/0 harness

[中文设计说明](design.zh-CN.md#3-决策工作流) · [Workflow syntax](workflows.md) · [Scheduler](../src/robochord/system210.py) · [Controllers](../src/robochord/control.py)

Use this harness to study where to put reasoning, how often to refresh targets and when to interrupt a policy chunk. RoboChord still has three public interfaces. `SystemModels` implements Model, `System210` implements Harness, and your simulator implements Environment. The numbered systems are roles inside this loop.

## Change one decision rule

```bash
python examples/system210.py --out runs/priority
```

The [example](../examples/system210.py) sorts three blocks. System 2 asks for alphabetical order. Once the first block reaches a bin, it switches to reverse alphabetical order. System 1 initially queues all three colors. System 0 inspects the gripper to choose between picking and placing.

| Replay | Tick 0 | Tick 1 | Tick 2 | Final order |
| --- | --- | --- | --- | --- |
| `interrupt.html` | Pick coral | Place coral | Discard two targets and pick mint | coral → mint → indigo |
| `drain.html` | Pick coral | Place coral | Defer the new goal and pick indigo | coral → indigo → mint |

At tick 2, inspect the events, buffered count and model roles. The two runs have the same observation up to that point. The **only** experimental change is `interruptible`. Try changing `chunk=3` to `chunk=1`. With no queued colors the two orders agree.

## Wire the three roles

```python
from robochord import Agent, GoalPlanner, ReachControl, ReachPolicy, System210, SystemModels
from robochord.envs import GymRobot

models = SystemModels(planner=GoalPlanner(), policy=ReachPolicy())
loop = System210(
    controller=ReachControl(gain=0.1),
    planner_hz=2,
    policy_hz=5,
    control_hz=25,
)
with Agent(models, loop, GymRobot("reach")) as agent:
    episode = agent.run("Reach the target", seed=2, max_steps=50)
episode.report("runs/reach.html")
```

This example requires `pip install -e ".[sim]"`. The [equivalent YAML](../configs/system210-reach.yaml) runs with `robochord workflow configs/system210-reach.yaml --out runs/reach`. For a core-only installation start with [tabletop](../configs/system210.yaml).

| Role | Input | Output | How to replace it |
| --- | --- | --- | --- |
| System 2 | Original task, observation, native action history and `delegate` tool. `Request.instruction` includes available target names and any active subgoal. | One `Action("delegate", {"instruction": "..."})` with 1–1024 characters including non-whitespace | Tool-calling LLM or VLM, or any local proposer. Omit `planner_hz` and `planner` to pass the original task to S1. |
| System 1 | Active goal as `turn.task`, current observation, native action history and the tools returned by the controller | One to `request.max_actions` typed targets | Local policy, HTTP tool calls or a compatible [VLA](vla.md). Use a single policy with S2 omitted for fused reasoning and action. |
| System 0 | Current native `Turn`, target and a `fresh` flag | Exactly one native `Action` per simulator step | `NativeControl` forwards each command once. `ReachControl` tracks XYZ in meters. Supply your own `Controller` to change this mapping. |

`GoalPlanner` delegates the original task unchanged. `ReachPolicy` reads `desired_goal` directly from state. They let you check the interfaces offline. The [priority example](../examples/system210.py) shows a planner whose instruction changes the policy's output.

### Write your own controller

Implement `targets(tools)` to return a tuple of target schemas, `reset()` to clear episode state and `control(turn, target, *, fresh)` to produce a native command. `fresh=True` means the loop just selected a target, including one from the queue. A held target gets `fresh=False` and a new sensor reading. A new goal may interrupt tracking before the next scheduled policy update. Define how your controller handles transitions.

The harness validates **all** targets before taking the first one. The runner validates the controller's action against the environment schema before each step. A new target can have different units and dimensions from the native action. For example, `ReachControl` accepts `reach(xyz)` in absolute world coordinates, compares it with `gripper_xyz` and emits a normalized four-component `control(values)`. This adapter is specific to FetchReach and PandaReach.

Use `system0: {controller: local, name: tracking, frequency: 25}` in a workflow and pass `factories={"tracking": MyController}` to `run_workflow`. For models the local binding is `{provider: local, name: my_policy}`. The mapping contains trusted zero-argument factories. YAML cannot import Python objects.

## Schedule and interrupts

```yaml
model: {provider: demo}
harness:
  type: system210
  system2:
    model: {provider: demo}
    frequency: 2
    replanning: hybrid
  system1: {frequency: 5, action_chunk: 1}
  system0: {controller: reach, frequency: 25, gain: 0.1}
  communication: {mode: synchronous, action_buffer: true, interruptible: true}
environment: {backend: mujoco, task: reach}
evaluation: {seed: 2, max_steps: 50, max_calls: 20}
```

`architecture: system210` is accepted in place of `type: system210`. Set the policy once, either as the top-level `model` or under `system1.model`. Leave out the whole `system2` block to skip planning.

- **Clock.** Frequencies are positive integers in simulation time with S2 ≤ S1 ≤ S0. The runner never sleeps. Tick 0 starts the episode. Each scheduled update occurs on the first tick at or after its boundary. At 25 Hz, a 2 Hz planner runs on ticks 0, 13, 25, 38 and so on. Event-driven updates can occur between these ticks. Scheduling gives no wall-clock latency guarantee.
- **Backends.** One S0 tick equals one environment step. YAML enforces 25 Hz for MuJoCo Fetch reach, pick and HandReach and 10 Hz for PyBullet PandaReach. Other tasks use a logical clock. In Python choose the rate yourself. The scheduler does not change simulator dynamics.
- **Targets.** S1 frequency controls when to select the next target. Policy inference occurs when the buffer needs refilling. The horizon is bounded by `action_chunk` and the remaining target slots. With `action_buffer: false` it is always one. Native controls require S1 and S0 to have the same rate, so one-shot commands are never automatically repeated.
- **Planning.** `periodic` uses the clock. `event_driven` plans initially and on each event. `hybrid` uses both. For the latter two, call `loop.request_replan()` during an episode or set `observation.state["replan"]` to true on a rising edge. Multiple outstanding events coalesce. The frequency field is required with S2, and only sets periodic cadence when periodic updates are enabled.
- **Interrupts.** A changed subgoal, or a forced refresh even with the same text, clears the queue and requests a new target immediately when `interruptible` is true. A periodic reply with unchanged text normally preserves the buffer. With interruption disabled, the latest goal waits until the next refill.
- **Concurrency.** `synchronous` waits for each plan. `asynchronous` waits for the first goal, then lets one S2 worker run concurrently with S1 and S0. The loop keeps the last accepted goal until a later tick sees a reply. A newer event invalidates a pending reply. Missed periodic updates never build a backlog. S1 inference still blocks when the buffer is empty. Use independent or thread-safe adapters and finite service timeouts. Fast simulations can finish before a reply is used. The runner discards unused replies and waits for the worker on exit.
- **Accounting.** S2 and S1 share `max_calls`, charged at dispatch even for discarded replies. The controller is a local callback outside that model budget. `decision_ms` measures time spent in foreground decisions and validation. It excludes worker time outside the foreground and final shutdown. Run synchronously for deterministic scheduling comparisons.

## Connect a vision planner and OpenPI

[This template](../configs/system210-vla.yaml) uses an Anthropic-compatible image and tool endpoint as S2 and an OpenPI policy as S1. The native controller forwards one normalized Fetch pick command per tick. Inspect the configuration offline with `robochord workflow configs/system210-vla.yaml --check`.

```python
from robochord import load_workflow, run_workflow


def run_openpi(policy, encode, map_action, base_url, model_id, key):
    config = load_workflow("configs/system210-vla.yaml")
    planner = config["harness"]["system2"]["model"]
    planner.update(base_url=base_url, name=model_id)
    return run_workflow(
        config,
        factories={"openpi": lambda: dict(policy=policy, encode=encode, map_action=map_action)},
        keys={"anthropic": key},
        output="runs/vision-policy",
    )
```

Install the [chat](providers.md), simulation and upstream policy dependencies. Use a trusted service because it receives state, history and a JPEG. Supply a compatible checkpoint. `encode(request)` builds the policy inputs from the observation. Leave `prompt` unset to forward the planned instruction. `map_action(row, request)` converts each output vector to Fetch's normalized `[dx, dy, dz, grip]`. The [fixture test](../tests/test_system_config.py) checks the wiring. Actual action semantics depend on your transforms. The separate `vision` provider ranks fixed skills and cannot emit arbitrary subgoal text.

## Inspect a trace

Every `Decision.system` carries the tick, control frequency, active goal, target, freshness, remaining buffer length and events. `Decision.roles` gives the order of model requests. The step records the executed native action. Use `Episode.load(path)` to inspect these objects or `robochord replay trace.json --report report.html` for a self-contained timeline. Old traces load without the optional system field.
