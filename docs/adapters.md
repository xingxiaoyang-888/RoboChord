# Write a RoboChord adapter

RoboChord uses structural Python protocols. Importing your implementation in a script is enough. You do not need a central registry, a base class or a fork.

## Start with the output type

`Model[T].propose(request)` returns `T`. `Harness[T].decide(turn, model)` consumes that same type and emits one or more `Action` objects. Only those actions cross the simulation boundary. See [the definitions](../src/robochord/contracts.py).

| Model reply | Harness | Example |
| --- | --- | --- |
| `Sequence[Action]` | `Stepwise` or `Chunked(n)` | Local vector policy or native tool call |
| `str` | `JsonHarness` | A JSON object containing exactly `name` and `arguments` |
| A domain result, such as the next color | A custom harness | The example below |

This script uses a color as the reply and lets the harness implement both tools. Place it outside the repository after installing the package.

```python
from robochord import Action, Agent, Model, Request, Turn
from robochord.envs import Tabletop


class LastColor:
    def propose(self, request: Request) -> str:
        return request.turn.observation.state["blocks"][-1]


class ColorHarness:
    def decide(self, turn: Turn, model: Model[str]) -> list[Action]:
        held = turn.observation.state["held"]
        if held is not None:
            return [Action("place", {"bin": held})]
        color = model.propose(Request(turn))
        return [Action("pick", {"block": color})]


with Agent(LastColor(), ColorHarness(), Tabletop()) as agent:
    ep = agent.run(Tabletop.task, seed=7)
    assert ep.success and ep.model_calls == 3
```

When a model can supply short plans, check `request.max_actions` before returning. When the controller needs feedback, returning a single action is valid even if more were requested. The runtime enforces `turn.remaining` on the final sequence. It counts calls made through the passed model, including repeated queries, and cannot see operations inside a custom client.

## Give a planner skills

With `SkillHarness(Stepwise(), skills)` the model proposes one named skill at a time. Each `Skill(tool, expand)` declares the arguments in a `Tool` schema and supplies a function `expand(turn, selection) -> Sequence[Action]`. The inner planner sees only skill tools and previous selections. The expander receives the original turn, including the environment tools and executed action history.

For a small example, add this to the script above. The planner chooses a block. The expander issues two native actions.

```python
from robochord import Skill, SkillHarness, Stepwise, Tool


class Choose:
    def propose(self, request: Request) -> list[Action]:
        name = request.turn.observation.state["blocks"][-1]
        return [Action("sort", {"color": name})]


def sort(turn: Turn, selection: Action) -> list[Action]:
    color = selection.arguments["color"]
    return [Action("pick", {"block": color}), Action("place", {"bin": color})]


tool = Tool(
    "sort",
    "Sort one block by color",
    {
        "type": "object",
        "properties": {"color": {"type": "string"}},
        "required": ["color"],
        "additionalProperties": False,
    },
)
harness = SkillHarness(Stepwise(), [Skill(tool, sort)])
with Agent(Choose(), harness, Tabletop()) as agent:
    ep = agent.run(Tabletop.task, seed=7, max_steps=6)
    assert ep.success and len(ep.decisions) == 3
    assert ep.decisions[0].skill.name == "sort"
```

The selected skill must pass validation before expansion. The whole native sequence must then fit `turn.remaining` and the environment's schemas. This example uses an even step budget. See [the Fetch skills](../examples/pick_skills.py) for variable-length plans and [the experiment guide](experiments.md#budgets-errors-and-replay) for call limits and failure handling.

## Control the information available to a model

A `Turn` includes the task, current observation, tool definitions, executed actions and remaining step budget. A `Request` adds instructions and a proposal horizon. Adapters own provider-specific preprocessing. Treat turn data as read-only. Build a new observation if your harness restricts the input. For example, this helper sends the image and omits the numerical state.

```python
from dataclasses import replace
from robochord import Observation, Request, Turn


def camera_request(turn: Turn) -> Request:
    if turn.observation.image is None:
        raise ValueError("Enable RGB for this harness")
    camera = Observation({}, turn.observation.image)
    return Request(replace(turn, observation=camera), instruction="Use the camera.")
```

Built-in chat clients send up to eight previous actions and the latest image when present. They do not send rewards or success labels. The runtime still records the full public observation locally. For a local VLA, see [policy_adapter.py](../examples/policy_adapter.py). Convert native tensors into finite Python numbers after applying the policy's expected scaling, frame transform and gripper convention.

## Add a simulator

Start from an environment declaring one action. This toy environment supports the same `Stepwise` harness as a continuous policy.

```python
from robochord import Action, Agent, Observation, Request, Stepwise, Tool, Transition


class Counter:
    tools = (
        Tool(
            "add",
            "Increase the counter by one.",
            {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
    )

    def reset(self, *, seed: int) -> Observation:
        self.n = 0
        return Observation({"n": self.n})

    def step(self, action: Action) -> Transition:
        self.n += 1
        done = self.n == 2
        return Transition(Observation({"n": self.n}), float(done), success=done)

    def close(self) -> None:
        pass


class Add:
    def propose(self, request: Request) -> list[Action]:
        return [Action("add")]


with Agent(Add(), Stepwise(), Counter()) as agent:
    assert agent.run("Reach two").success
```

### Environment adapter checklist

1. Declare a stable tool set for the episode. Use JSON Schema draft 2020-12 with required names, dimensions and bounds. Examples include [Tabletop](../src/robochord/envs/tabletop.py) and [GymRobot](../src/robochord/envs/robotics.py).
2. Reset with a seed and return a fresh JSON-serializable dictionary, plus optional JPEG bytes. Copy simulator buffers. Reused mutable state can otherwise change previous steps.
3. Treat each `step` as one environment action. Use Python floats for reward and Python booleans for flags. A missing success label is `None`. Expose task feedback intended for a policy in the observation.
4. Return a meaningful state even for valid but ineffective actions, such as picking an unavailable block. The runtime rejects actions outside the schema before executing that decision.
5. Close rendering and simulation resources in `close`. Use `with Agent(...)` so the caller closes the environment even if an adapter raises. Initialize per-episode model or harness state when history is empty, or create a fresh instance per episode.

`GymRobot("SomeRegistered-v0")` accepts registered environments with finite 1-D floating Box actions and JSON-compatible observations. Register other environments yourself before construction. `GymRobot` forwards keyword arguments to `gymnasium.make`. Its built-in goal signal reads `info["is_success"]` when present. For discrete actions, unusual goal semantics or other sensors, implement the protocol directly.

## Trace semantics

`episode.summary()` returns aggregate counts. `episode.steps[i].decision` indexes `episode.decisions` from zero. A decision's `proposed` count can exceed the number of executed actions when the environment stops during a chunk. Decision time includes the harness and model. Environment time includes stepping and optional capture. Neither number alone is end-to-end wall time.

`episode.save(path)` writes versioned JSON. Read it with `Episode.load(path)` to recover the recorded trajectory without the simulator. If the harness or simulator raises during the loop, the original exception propagates and `agent.last_episode` retains completed steps. Use `images=True` to embed JPEG frames as Base64. `episode.report(path)` embeds frames if they exist. Both write the task, model label, executed actions and public states. Do not put secrets in these fields. Keep untrusted plug-in code outside your process.
