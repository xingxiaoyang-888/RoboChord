# Robot simulation

Use this guide when connecting a policy that outputs a native action vector. For a first run without graphics or physics dependencies, use [the symbolic tabletop](../README.md).

## Pick a task

```bash
python -m pip install -e ".[sim]"
robochord run reach --seed 7
robochord run pick --seed 7 --chunk 4 --trace runs/pick.json
robochord run hand --seed 7
robochord run humanoid --steps 10
```

The preset determines the physical objective and the model's default instruction. Overriding the text of an instruction does not change the environment goal. The included policies consume the public state and do not interpret free-form language.

| Preset | Active controls in order | Public observations | Evaluation |
| --- | --- | --- | --- |
| [`reach`](https://robotics.farama.org/envs/fetch/reach/) | `[dx, dy, dz, 0]`. The gripper is locked. | End-effector position and desired position | First time inside the target radius |
| [`pick`](https://robotics.farama.org/envs/fetch/pick_and_place/) | `[dx, dy, dz, grip]`. Use −1 to close and +1 to open. | Gripper, block and finger positions, desired block position | First time the block reaches the goal, even while held |
| [`hand`](https://robotics.farama.org/envs/shadow_dexterous_hand/reach/) | 20 normalized joint targets. Wrist 2, index 3, middle 3, ring 3, little 4, thumb 5 | Joint state, five fingertip positions and five desired positions | First time the combined fingertip error falls below the threshold |
| [`humanoid`](https://gymnasium.farama.org/environments/mujoco/humanoid/) | 17 motor controls. Abdomen 3, right leg 4, left leg 4, right arm 3, left arm 3 | Native Humanoid state vector | No success flag. The default policy sends zeros to check the interface only. |

Fetch and HandReach accept values between −1 and +1. The first three Fetch commands scale by 0.05 m in the world frame. HandReach uses absolute position control by default. Humanoid accepts values between −0.4 and +0.4. Read the active bounds from `env.tools[0].parameters` when using a different Gymnasium task.

## Test one policy with and without a camera

The following check requires a working OpenGL context. It runs Fetch twice, holding the seed, state-based policy and harness constant. The assertions compare the exact actions, rewards and states across both episodes.

```python
from robochord import Agent, Chunked
from robochord.envs import GymRobot
from robochord.models import DemoPolicy


def rollout(rgb):
    robot = GymRobot("pick", rgb=rgb)
    with Agent(DemoPolicy(), Chunked(4), robot) as agent:
        return agent.run(robot.task, seed=7)


state = rollout(False)
camera = rollout(True)
assert state.stop == camera.stop == "success"
assert state.initial.state == camera.initial.state
for a, b in zip(state.steps, camera.steps, strict=True):
    assert a.action == b.action and a.reward == b.reward
    assert a.observation.state == b.observation.state
camera.report("runs/pick.html")
```

The Fetch and HandReach render callbacks in the pinned Gymnasium Robotics version perform an extra MuJoCo forward pass to update visual markers. Fetch reads cached body poses when applying the next command. To keep camera capture from changing the trajectory, RoboChord temporarily draws markers at the observed coordinates and restores them even if drawing fails. The [headless regression test](../tests/test_sim.py) runs real physics and substitutes only the final pixel output. The script above additionally exercises the graphics backend.

Enabling `--rgb` includes a JPEG alongside the numeric state. A model reading camera images may choose different actions. For vision-only evaluation, [filter the observations in your harness](adapters.md#control-the-information-available-to-a-model). If the host cannot initialize OpenGL, omit `--rgb` and use the state-only trace.

## Connect another task

Pass the registered Gymnasium ID to `GymRobot`, for example `GymRobot("Pendulum-v1")`. The bridge accepts a non-empty one-dimensional floating-point `Box` with finite limits and supports different bounds for each element. For other action spaces, [write a custom environment](adapters.md#add-a-simulator).

1. Inspect `env.tools` and one seeded observation before adapting a policy. Turn arrays and tensors into lists of finite numbers. Apply any coordinate, scaling and gripper conversion required by your model.
2. Emit `Action("control", {"values": vector})` per simulation step. The adapter checks the shape and bounds before casting to the native dtype. It will reject an out-of-range value even if converting to float32 would round it into range.
3. The bridge retains nested fields with string keys and converts NumPy arrays and scalars into independent JSON values. A missing or null `info["is_success"]` becomes `None`. An explicit boolean or numeric 0 or 1 is treated as a success label.
4. Use `with Agent(...)` to release resources on exit. If controlling the environment directly, call `env.close()` in a `finally` block.

For a working local policy adapter, see [examples/policy_adapter.py](../examples/policy_adapter.py).
