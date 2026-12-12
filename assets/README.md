# Tabletop assets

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

## Run a contact experiment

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

## Add objects to a MuJoCo scene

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

## Export to another simulator or machine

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
