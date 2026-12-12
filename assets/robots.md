# Robot models

Install `python -m pip install -e ".[sim]"` from the repository root. The [adapter](../src/robochord/assets/robots.py) reads installed MJCF and mesh files locally. The catalog itself works without MuJoCo. No robot files are downloaded at import or run time.

| ID | Native controls | Scene support | Local source |
| --- | --- | --- | --- |
| `panda` | 7 arm joints and 2 fingers | Tabletop or standalone | Gymnasium-Robotics 1.4.2 |
| `shadow-hand` | 20 actuators for 24 joints | Tabletop or standalone | Gymnasium-Robotics 1.4.2 |
| `ur5e` | 6 arm joints, bare tool attachment site | Tabletop or standalone | MuJoCo Menagerie checkout |
| `fetch` | Motion capture target and 2 fingers | Native pick-and-place scene | Gymnasium-Robotics 1.4.2 |
| `humanoid` | 17 motors | Native locomotion scene | Gymnasium 1.4.0 |

## Place a robot in the lab

```python
import mujoco

from robochord.assets.robots import reset_robot
from robochord.assets.scenes import scene_xml

name = "panda"
xml = scene_xml(
    {
        "stage": "workbench",
        "robot": name,
        "objects": [{"name": "fruit", "asset": "apple", "xy": [0.15, 0.12]}],
    }
)
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
reset_robot(model, data, name)
data.ctrl[0] += 0.08
mujoco.mj_step(model, data, nstep=300)
print(data.body("fruit").xpos)
```

To inspect a robot on its own, replace the model construction with
`from robochord.assets.robots import load_robot` and `model = load_robot(name)`.
Create fresh data and call `reset_robot(model, data, name)` before stepping.
The initial arm targets keep the joints in range. Humanoid needs a balancing controller to stay upright.

For custom XML, call `add_robot(root, "panda", position=(-0.44, 0, 0), yaw=0)` from
`robochord.assets.robots` on a MuJoCo tree with `<compiler angle="radian"/>`.
Use one mount per model. Its original joint, actuator and asset names are retained.
The host supplies solver settings, cameras and lights. The adapter omits standalone
keyframes, hides collision overlays and adds a visual support for an elevated
Shadow Hand. The three tabletop models reset independently of scene objects.
Fetch and Humanoid reset their entire native scene.

## Supply the UR5e files

Use an existing trusted [Menagerie checkout](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/universal_robots_ur5e)
or fetch the tested revision with Git from a new directory.

```bash
git init menagerie
git -C menagerie remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
git -C menagerie sparse-checkout set universal_robots_ur5e
git -C menagerie fetch --filter=blob:none --depth=1 origin 526cc497b73413ecd990200b926be9357c6e6b26
git -C menagerie checkout --detach FETCH_HEAD
```

Set `ROBOCHORD_MENAGERIE` to the absolute path of `menagerie` for scene recipes and
[tests](../tests/test_asset_robots.py). In Python you can also call
`load_robot("ur5e", menagerie="menagerie")`. Both paths expect
`universal_robots_ur5e/ur5e.xml` and its sibling `assets/` directory.

## Provenance

The wheel contains the adapter. The meshes and source XML remain with their providers.
Composed robot scenes use absolute mesh paths. Share the recipe and provider revision
so others can resolve their local copies.

- Gymnasium-Robotics uses the [MIT license](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/LICENSE).
  Its [Franka files](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/assets/kitchen_franka/franka_assets/assets.xml) credit Vikash Kumar under Apache terms.
  The [asset notices](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/assets/LICENSE.md) document Fetch Robotics, Shadow Robot and Apache 2.0 code. Keep the notices with the corresponding sources.
- Gymnasium supplies [Humanoid](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/humanoid.xml) under its [MIT license](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/LICENSE).
- The UR5e folder carries the ROS Industrial Consortium [BSD 3-Clause license](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/universal_robots_ur5e/LICENSE).
