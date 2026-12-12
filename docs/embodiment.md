# Run one policy on different robots

`EmbodiedEnv` separates a policy's tools and observations from a simulator's native interface. The simulator still owns its dynamics, task, rewards and termination conditions. The [example](../examples/embodiment.py) keeps a `ReachPolicy` instance and a `Stepwise` harness fixed while switching between FetchReach (MuJoCo) and PandaReach (PyBullet).

## Inspect a run

```bash
python -m pip install -e ".[sim]"
python examples/embodiment.py --backend mujoco --out runs/body
```

With the [PyBullet extra](backends.md) installed, run `python examples/embodiment.py --backend pybullet --out runs/body`. Use `--backend both` in an environment with both simulators. Add `--rgb` to include camera frames when rendering is available.

Open `runs/body/mujoco.html` or `runs/body/pybullet.html`. The first few steps illustrate how a fixed goal produces different commands.

| Boundary | What crosses it |
| --- | --- |
| Simulator to embodiment | Latest gripper pose, goal and optional image, along with the robot's other sensors |
| Embodiment to policy | Three XYZ vectors in meters, `gripper_xyz`, `achieved_goal` and `desired_goal`, plus the optional camera image |
| Policy to embodiment | A `reach(xyz)` target in the simulator's world frame, recorded as `Step.action` |
| Embodiment to simulator | A normalized `control(values)` vector, recorded as `Step.native_action` |

`ReachEmbodiment` uses [ReachControl](../src/robochord/control.py) to scale each component of the position error by `gain / 0.05` and clip it to [-1, 1]. Gripper input stays at zero. This mapping is specific to FetchReach-v4 and PandaReach-v0. The two worlds have different origins, initial states, step durations and success criteria. The policy reads each simulator's own target. Matching seeds across robots do not make them paired experiments.

## Configure the interface

[The workflow](../configs/embodiment.yaml) selects the same policy with `provider: demo` and `embodiment.type: reach`.

```bash
robochord workflow configs/embodiment.yaml --out runs/absolute
```

To run that workflow on PandaReach, replace just the environment section.

```yaml
environment:
  backend: pybullet
  task: PandaReach-v0
  embodiment: {type: reach, gain: 0.3}
```

Each public command advances the simulator **once**. The harness sees the public tool space, and its history contains the public actions. Read `Step.native_action` to audit the translation. With a plain environment this optional field is empty. To hold one target across several native updates, use the [System 2/1/0 reach controller](system210.md) on an unwrapped simulator. Use one XYZ conversion per pipeline.

## Bring another embodiment

Implement the three methods in the [Embodiment protocol](../src/robochord/embodiment.py). A stateful adapter may also define `reset(*, seed)` to clear memory before each episode. Here a simulated carriage accepts signed motor increments. The policy sees absolute positions.

```python
from robochord import Action, Observation, Tool


class Carriage:
    def tools(self, native):
        if len(native) != 1 or native[0].name != "move":
            raise ValueError("Expected a carriage with a move tool")
        return (
            Tool(
                "seek",
                "Set an absolute position in cm.",
                {
                    "type": "object",
                    "properties": {"x": {"type": "integer", "minimum": 0, "maximum": 8}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            ),
        )

    def observe(self, native):
        return Observation({"x": native.state["position"]}, native.image)

    def act(self, action, native):
        delta = action.arguments["x"] - native.state["position"]
        return Action("move", {"x": min(max(delta, -2), 2)})
```

Use `EmbodiedEnv(simulator, Carriage())` in Python. For YAML, set `environment.embodiment` to `{type: local, name: carriage}` and include `"carriage": Carriage` in the Python factories passed to `build_agent` or `run_workflow`. Supply a matching simulated backend and a policy that emits `seek(x)`. The [offline tests](../tests/test_embodiment.py) include a complete carriage simulator.

The wrapper validates public actions before translation and native actions before stepping. It passes independent copies of simulator observations to `observe` and `act`. Choose which sensors and images to expose in `observe`. Reward, success and terminal flags pass through unchanged. Reset after a terminal result or any failure during translation or stepping. Closing the wrapper closes its underlying simulator.
