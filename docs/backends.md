# Simulation backends

## CPU PyBullet

```bash
python -m pip install -e ".[bullet]"
robochord workflow configs/pybullet.yaml --out runs/panda
```

[The PandaReach task](../src/robochord/envs/bullet.py) uses the Franka Panda URDF from the PyBullet data package. It starts a private DIRECT connection, solves inverse kinematics for the gripper and runs 24 physics steps at 240 Hz per command. XYZ deltas are in world coordinates at 0.05 m per unit. The last control targets the fingers from closed (−1) to open (+1). The red marker has no collision geometry. The goal is a distance below 0.025 m between the gripper link and the center of the marker. Rewards are negative distances in meters. TinyRenderer supplies CPU camera images. The tested stack is Linux x86-64, Python 3.10, PyBullet 3.2.7 and NumPy 1.26.4. Some platforms require a source build of PyBullet.

## Tensor bridges

Both bridges run one environment at a time. They use the same `Agent`, `Model` and `Harness` as the [MuJoCo presets](simulation.md). Choose a policy trained for the target task's control convention. The zero commands below test the wiring.

## ManiSkill 3

Use a dedicated Python environment. Install PyTorch for your platform, then the SDK and simulator from the repository root.

```bash
python -m pip install -e .
python -m pip install "mani-skill==3.0.1" pillow
```

This example uses the default Panda and its controller in `Empty-v1`. The scene has a ground plane and an articulated robot. The task exposes no success flag. CPU state mode disables the renderer. Some tasks create render materials during scene construction regardless of the camera setting. In particular, `PickCube-v1` with ManiSkill 3.0.1 failed during cube creation on a Linux host without a compatible rendering device. Use a configured rendering machine for that task. For RGB, enable `rgb=True` on a machine with a configured Vulkan renderer. The JPEG comes from the task's render camera. The policy still receives the state vector.

```python
from robochord import Agent, Stepwise
from robochord.envs.bridge import make_bridge
from robochord.models import ZeroPolicy

env = make_bridge("maniskill", "Empty-v1", device="cpu")
with Agent(ZeroPolicy(), Stepwise(), env) as agent:
    run = agent.run("Exercise the Panda controls.", max_steps=5, seed=7)
    run.save("runs/mani-panda.json", images=True)
    print(run.summary())
```

The factory sets `obs_mode="state"`, `num_envs=1` and the requested physics device. Use `device="cuda:0"` for a supported CUDA installation. See the [ManiSkill quickstart](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html) for assets and task-specific setup, and [ManiSkill's backend options](https://github.com/haosulab/ManiSkill/blob/v3.0.1/mani_skill/envs/sapien_env.py) for rendering requirements.

## Isaac Lab on Isaac Sim

The adapter targets the [Isaac Lab 2.3 launch sequence](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/scripts/environments/zero_agent.py) and registered single-agent Gymnasium tasks such as [Isaac-Reach-Franka-v0](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/config/franka/__init__.py). Install RoboChord in your existing Isaac Lab environment. This project does not install Isaac Sim, handle licensing or provision NVIDIA drivers.

```bash
python -m pip install -e .
python examples/isaac_lab.py --task Isaac-Reach-Franka-v0 --device cuda:0 --steps 5
robochord replay runs/isaac.json --report runs/isaac.html
```

For RGB, install Pillow in that environment and add `--rgb` to the example. The standalone factory starts a headless Kit app before importing task registrations. It enables cameras for RGB, parses the task config with one environment and closes the app after the simulator. Run repeated seeds inside the same `with Agent(...)` block to reuse the running app.

If your process already has a running `AppLauncher`, pass `app=launcher.app` to `make_bridge("isaaclab", "Isaac-Reach-Franka-v0", device="cuda:0", app=launcher.app)`. The caller keeps ownership of the app and must enable cameras at startup for RGB. Closing the bridge still closes the task. Use a single live simulation context.

[Manager-based Isaac Lab tasks](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/envs/manager_based_rl_env.py) can reset completed environments inside `step`. The bridge marks that last observation with `autoreset=True` and stops. Its pixels and state may show the new episode. Use the task's termination and reward signals to interpret the transition. The bridge leaves success unknown if the task does not supply it explicitly.

## Data contract and custom tasks

- Use `Action("control", {"values": [...]})`. The native single-action space must be a one-dimensional float32 Box. The bridge validates dimensions and limits before sending a float32 tensor of shape `(1, D)` on the simulator's device. It preserves finite bounds. An infinite endpoint is replaced with the corresponding sign of `unbounded_limit`, default `1.0`. This is an adapter limit. There is no action clipping, normalization or unit conversion.
- A seeded reset returns `state["observation"]` with the leading batch dimension removed. For grouped observations the `policy` group is selected. Critic data is excluded. RGB frames must be uint8, channel-last, with an optional leading batch of one.
- Reward, termination, truncation and optional `info["success"]` or `info["is_success"]` must each have exactly one value. Multiple environments, multi-agent actions and arbitrary multi-camera sensor dictionaries need a custom adapter.
- To supply your own simulator, construct `TensorBridge(env, "my-task", rgb=False)` from `robochord.envs.bridge`. The Gym-style object must implement reset, step and close, and expose `num_envs`, `device` and `single_action_space` through `env.unwrapped`. A custom Isaac Sim scene needs a wrapper implementing those operations and optional `render()`. Pass `autoreset=True` if the wrapper resets terminated transitions automatically. Raw USD stages are outside this interface.

## Validation boundary

[Bridge tests](../tests/test_bridge.py) exercise the factories, ownership, action checks, nested observations, camera conversion and stop conditions with Gymnasium spaces and stand-ins for simulator SDKs. A separate local probe used real CPU PyTorch tensors with a synthetic environment. These tests require no NVIDIA installation and do not establish Isaac Sim execution or task success. Use the example above in your own installation for a runtime check.
