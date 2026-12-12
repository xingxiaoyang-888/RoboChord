# RoboChord · Groceries

Twelve tabletop objects from [Kenney Food Kit 2.0](https://kenney.nl/assets/food-kit).
The meshes and shared texture are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
See [the original notice](LICENSE-Kenney.txt) and [catalog](catalog.json) for source details
and the archive SHA-256. The RoboChord software is MIT licensed.

## Using the exported pack

Run `robochord assets --export groceries` to create this portable layout, or unpack
the ZIP. Keep the folders together. All file references inside the pack are relative.

- `scenes/groceries.xml` is a complete MuJoCo scene. Select the `shelf` camera.
- `objects/apple/apple.xml` is a single free body called `object` above a plane
  called `floor`. Each object has a matching scene.
- `objects/apple/apple.urdf` is one rigid body with its origin at the center
  of its bounding box. Supply your own floor and spawn position.
- `meshes/` contains the OBJ meshes, shared MTL and original PNG palette.
  Use these directly if your simulator has its own object loader.

From the root of the exported pack with MuJoCo installed:

```python
import mujoco

model = mujoco.MjModel.from_xml_path("scenes/groceries.xml")
data = mujoco.MjData(model)
mujoco.mj_step(model, data, nstep=300)
print(data.body("apple").xpos)
```

With PyBullet installed:

```python
import pybullet as p

client = p.connect(p.DIRECT)
try:
    p.setGravity(0, 0, -9.81)
    plane = p.createCollisionShape(p.GEOM_PLANE)
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=plane)
    body = p.loadURDF("objects/apple/apple.urdf", [0, 0, 0.1], flags=p.URDF_USE_INERTIA_FROM_FILE)
    for _ in range(240):
        p.stepSimulation()
    print(p.getBasePositionAndOrientation(body)[0])
finally:
    p.disconnect(client)
```

## Simulation assumptions

Coordinates are Z-up. `size` is the full X/Y/Z bounding box in metres.
The conversion rotates, centers and uniformly scales each source mesh,
preserves normals and UVs, and removes duplicate triangles. Each visual has
a separate contact representation. Fruit uses convex hulls, round containers
use cylinders, and the remaining objects use boxes.

Dimensions, mass (kg), friction and center of mass are illustrative defaults.
Inertia assumes a uniform cylinder or bounding box, including for fruit.
The engines have different contact solvers. Calibrate these values before
using the objects for quantitative experiments. The exported XML and URDF
files are editable snapshots. Editing the JSON alone will not regenerate them.
