# Scene library

[简体中文](README.zh-CN.md) · [Robot sources](robots.md) · [Editable example](../configs/scene.yaml) · [Contact tests](../tests/test_scene_workflow.py)

Pick a robot, a surface and a task. Keep the layout constant while you change the harness,
or run the same policy under different contact conditions. These are MuJoCo camera frames.

| Workbench · Panda | Kitchen · pick and place |
| :---: | :---: |
| ![Panda and groceries](workbench.png) | ![Gantry carrying a can](kitchen.png) |
| **Office · sliding drawer** | **Warehouse · stacking** |
| ![An open sliding drawer](office.png) | ![Cube held above the table](warehouse.png) |

## Run an experiment

Install from the repository root. Browsing, validating and exporting also work with the base package.

```bash
python -m pip install -e ".[sim]"
robochord assets --library
robochord assets --library --json
robochord assets --library --export runs/library
robochord workflow runs/library/workflows/insert.yaml --check
robochord workflow runs/library/workflows/insert.yaml --out runs/insert
```

Open `runs/insert/seed-7.html`. Look at the two finger contacts before the peg rises,
its height on approach, then its support at the bottom of the socket. Set `rgb: true` in
the workflow before running to capture images. Use a new output directory for each run.

The portable export has a [machine-readable index](../src/robochord/assets/library.py),
15 MuJoCo scenes including the gallery, nine standalone scene descriptions in `templates/`,
nine complete editable experiments in `workflows/` and the individual groceries below.
Each file is a snapshot. Edit the workflow you intend to run. The original
`robochord assets` command still lists the grocery subset.

## Describe your own scene

The following workflow moves a can in the kitchen. Save it as `my-lab.yaml` and run
`robochord workflow my-lab.yaml --out runs/my-lab`.

```yaml
model: {provider: demo}
harness: {type: chunked, chunk: 3}
environment:
  backend: scene
  rgb: false
  scene:
    stage: kitchen
    robot: gantry
    camera: detail
    surface: wood
    objects:
      - {name: tin, asset: can, xy: [-0.16, -0.10], material: polymer, mass: 0.32}
    fixtures:
      - {name: button, asset: switch, xy: [0.26, 0.17]}
    task: {type: pick-place, targets: {tin: [0.16, -0.07]}}
evaluation: {seed: 7, max_steps: 40}
```

- Use `workbench`, `kitchen`, `office` or `warehouse`. The 1.20 × 0.80 m tabletop
  has its center at the origin and its surface at Z = 0. Background furnishings
  are visual. The floor and table provide contact. Choose `overview`, `top` or `detail`.
- Give each object and fixture a unique lowercase name. `xy` gives its center in metres.
  Optional `yaw` rotates it in radians. Object `mass` is in kg. Available primitives are
  `cube`, `brick`, `peg` and `puck` in addition to the 12 groceries.
- `surface` and per-object `material` choose contact parameters. Presets include `wood`,
  `steel`, `rubber`, `felt`, `polymer` and `ice`. These set sliding friction and contact
  response, independent of appearance. Both surfaces affect contact. Try changing
  **both** to `ice`. Values are illustrative. Layouts are deterministic across seeds.
- The gantry accepts X/Y positions within ±0.42/0.28 m, a pad-center Z of 0.018–0.29 m
  and two independent finger positions. The palm and pads collide. The frame is visual.
  Allow clearance when placing fixtures. Validation checks schema and references,
  leaving reachability and collision checks to the experiment.

## Task templates

Set `environment.scene` to one of the template IDs or edit its [source](../src/robochord/assets/templates).
The task determines how progress is measured. The top-level instruction can be changed independently.

| Template | Goal | What to inspect |
| --- | --- | --- |
| `push` | Move the puck to its XY target without lifting | Table friction and drift |
| `pick-place` | Lift the can, transport and release | Pad contact, lift and support |
| `stack` | Place `item` on the movable `support` | Body contact and final height |
| `insert` | Set a 40 mm peg inside a 52 mm square socket | Alignment, wall clearance and seating |
| `sort` | Move each named object to its own target | Order, release and final positions |
| `drawer`, `cabinet`, `faucet`, `switch` | Drive a named fixture to a fraction of its travel | Joint value and handle position |

The four `actuate` templates directly command a slide or hinge. They exercise mechanism
motion and do not demonstrate a robot opening a door. The faucet models a lever only.
The [gantry policy](../src/robochord/models/scene.py) uses waypoints from the initial
observation. It assumes clear paths, aligned grasps and pushes along X. Changing a
layout may require a new policy. All object motion comes from simulated dynamics.

## Replace one component

Run [stepwise](../configs/scene.yaml) and [chunked](../configs/scene-chunked.yaml) with
the same stack scene. The first asks for one waypoint per call. The second requests
three. To use a new controller, bind a [local model](../docs/workflows.md) or build an
`Agent` around [SceneEnv](../src/robochord/envs/scene.py).

At 4 Hz, emit `control(values)` with one normalized target per `channels` entry, in
the range [−1, 1]. Each entry maps linearly to the corresponding native `ranges` row.
`targets` holds the current native setpoints. A step interpolates for 0.20 s and holds
for 0.05 s. The initial observation stores the layout. Later observations expose joint
state, object positions, fixture handles, lift history and sampled contact pairs.
Shorter contacts can occur between samples.

```python
from robochord import Agent, Stepwise
from robochord.assets.scenes import scene_spec
from robochord.envs.scene import SceneEnv
from robochord.models.scene import ScenePolicy

spec = scene_spec("stack")
spec["stage"] = "office"
env = SceneEnv(spec)
with Agent(ScenePolicy(), Stepwise(), env) as agent:
    episode = agent.run(env.task, seed=7)
episode.report("office.html")
```

For raw MuJoCo, use `scene_xml(spec)` from `robochord.assets.scenes`.
The task is optional for XML generation. Select the `home` keyframe for the gantry.
For [Panda, Shadow Hand and UR5e](robots.md), call `reset_robot` after compiling
and supply your own controller. The [Panda push](../examples/panda_push.py) demonstrates
fixed joint waypoints and measured fingertip contact. Fetch and Humanoid retain
their native scenes. External robot files are loaded locally and excluded from
portable packs. The composed scenes use MuJoCo. Only the 12 grocery bodies below
also have PyBullet URDFs.

## Tabletop objects

Keep a policy fixed and switch from a pear to a carton. What changes at first contact?
The **Groceries** collection ships with RoboChord. All 12 bodies have textured meshes,
collision shapes and editable physics values. Listing and exporting work offline with
the base package.

![Twelve movable objects in the MuJoCo groceries scene](gallery.png)

| Back row | Middle row | Front row |
| --- | --- | --- |
| `carton` | `pear` | `chocolate-wrapper` |
| `soda-can` | `can` | `apple` |
| `bottle-ketchup` | `peanut-butter` | `tomato` |
| `carton-small` | `orange` | `waffle` |

### Run a contact experiment

From the repository root, run the same feedback policy on two objects.

```bash
python -m pip install -e ".[sim]"
python examples/push_object.py --object pear --rgb --out runs/pear
python examples/push_object.py --object carton --rgb --out runs/carton
```

Open each `seed-7.html` locally. Compare the first `contact`, the paddle's X
coordinate and the object's path to the green disk. Omit `--rgb` to run without a
display. The [example](../examples/push_object.py) uses a one-axis velocity-controlled
paddle. Its face height and starting position adapt to the object's dimensions.
The policy reads the object position at 10 Hz. Replace `PushPolicy` or `Stepwise`
to test a different model or harness while keeping the scene.

### Add objects to a MuJoCo scene

```python
import xml.etree.ElementTree as ET
import mujoco
from robochord.assets import get_object

scene = ET.fromstring("""
<mujoco>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.025" size=".4 .3 .025"/>
  </worldbody>
</mujoco>
""")
for name, kind, x in [("left", "apple", -0.12), ("center", "can", 0), ("right", "apple", 0.12)]:
    obj = get_object(kind)
    obj.add_to(scene, name=name, position=(x, 0, obj.size[2] / 2 + 0.002))

model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
data = mujoco.MjData(model)
mujoco.mj_step(model, data, nstep=300)
print(data.body("center").xpos)
```

`add_to` accepts a MuJoCo XML root and a unique body name. Coordinates give the
**center** in metres, with Z up. It returns the new XML body for edits before
compilation. Repeated objects share one mesh. For a standalone scene, use
`mujoco.MjModel.from_xml_string(get_object("pear").mjcf)`. Both APIs use local
absolute paths. Keep your own relative robot mesh paths resolvable when compiling.

### Export to another simulator or machine

```bash
robochord assets
robochord assets --json
robochord assets --export runs/groceries
```

Choose a new or empty directory. The portable pack includes one complete MuJoCo
scene (`scenes/groceries.xml`), **12 individual MJCF scenes** and **12 URDF bodies**
under `objects/<name>/`, the [meshes](../src/robochord/assets/meshes), texture,
catalog and license. Move the whole pack together. See the
[loading examples](../src/robochord/assets/README.md) for MuJoCo and PyBullet.
Robot models for [existing simulation tasks](../docs/simulation.md) come from
their respective environment packages. This collection is independent of those
tasks. Isaac Sim import has not been tested.

## Sources and physical assumptions

[Kenney Food Kit 2.0](https://kenney.nl/assets/food-kit) provides the visual
meshes and texture under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
See the [original notice](../src/robochord/assets/LICENSE-Kenney.txt).
The [catalog](../src/robochord/assets/catalog.json) records the source checksum,
units, dimensions, masses and contact geometry. RoboChord chooses nominal
dimensions and physics parameters. Calibrate them for experiments that require
measured contact behavior. The [physics tests](../tests/test_asset_physics.py)
check loading, gravity, contacts and settling.

To reproduce the conversion, download the original Food Kit 2.0 ZIP and run
`python tools/prepare_food.py path/to/food-kit.zip --out runs/rebuilt`.
The [converter](../tools/prepare_food.py) checks the archive hash before reading
the selected OBJ files. It rotates, centers and uniformly scales each mesh and
removes duplicate faces. Additions should retain source and redistribution
terms, declare metric dimensions and mass, use a suitable collision proxy, and
pass the same drop tests.
