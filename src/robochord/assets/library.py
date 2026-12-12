"""Browse and export the scene library without importing a physics backend."""

from __future__ import annotations

import json
import shutil
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from textwrap import indent

from . import _ROOT, export_assets, list_objects
from .fixtures import FIXTURES
from .robots import ROBOTS, TABLETOP_ROBOTS
from .scenes import MATERIALS, PARTS, TASKS, TEMPLATES, scene_spec, scene_xml
from .stages import STAGES

_GUIDE = """# RoboChord scene library

Keep the folders together. All exported MuJoCo XML files use relative paths.
Use [library.json](library.json) as the index. Sizes are XYZ spans in metres,
mass is in kg, and yaw is in radians. Contact presets give sliding friction,
the time constant in seconds and the damping ratio. These are simulation defaults.

- `scenes/stage-*.xml` provides empty rooms. Each tabletop spans 1.20 × 0.80 m
  with its top at Z = 0. The table and floor collide. Background furniture is visual.
- `scenes/gantry.xml` adds a Cartesian gantry and two actuated fingers.
- Each `templates/*.yaml` has a matching `scenes/*.xml` snapshot. The XML defines
  the physics. The YAML also describes the task for RoboChord. Editing the YAML
  does not change a previously exported XML file.
- Each `workflows/*.yaml` contains a full, editable RoboChord experiment. With
  RoboChord and its sim extra installed, run
  `robochord workflow workflows/stack.yaml --out runs/stack` from this directory.
  Set `rgb: true` under `environment` for images on a machine with a renderer.
- [Groceries](README.md) covers the individual MJCF and URDF food objects.
  The cube, brick, puck and peg are generated directly in the task scenes.

## Open a scene

From the pack root with MuJoCo installed, load a scene and hold the initial pose.
In a gantry scene select the `home` keyframe before stepping. All-zero controls
would lower the wrist and close both fingers.

```python
import mujoco as mj

model = mj.MjModel.from_xml_path("scenes/pick-place.xml")
data = mj.MjData(model)
mj.mj_resetDataKeyframe(model, data, model.key("home").id)
mj.mj_step(model, data, nstep=200)
print(data.body("tin").xpos)
```

Choose the `overview`, `top` or `detail` camera. Gantry position controls
`gantry_x`, `gantry_y`, `gantry_z`, `front` and `rear` use metres.
Fixture-only scenes start with zero controls. To actuate a fixture, vary
`<instance>_drive` within its control range in metres for the drawer or radians
for a hinge. A fixture drive directly targets the joint.

## Scope and credits

RoboChord's original models and templates use the [MIT license](LICENSE).
The Kenney meshes and texture are [CC0](LICENSE-Kenney.txt). See
[catalog.json](catalog.json) for provenance. Other robots are indexed for
local use through RoboChord. Their files are excluded from this pack and
retain their upstream licenses. Check the `dependency` and `tabletop` entries
in the index before choosing a robot. No network access is needed to load
the exported scenes.
"""


def library() -> dict[str, dict]:
    """Return an independent, JSON-ready inventory including local robot requirements."""
    objects = {
        obj.name: dict(
            size=list(obj.size),
            mass=obj.mass,
            collision=obj.collision,
            source="Kenney Food Kit 2.0",
        )
        for obj in list_objects()
    }
    for name, (size, mass, shape, _) in PARTS.items():
        objects[name] = dict(size=list(size), mass=mass, collision=shape, source="RoboChord")
    robots = {
        "gantry": dict(
            description="Cartesian gantry with two actuated fingers.",
            dependency="MuJoCo",
            tabletop=True,
            bundled=True,
        )
    }
    for name, description in ROBOTS.items():
        dependency = "Gymnasium" if name == "humanoid" else "Gymnasium-Robotics"
        if name == "ur5e":
            dependency = "Local MuJoCo Menagerie checkout via ROBOCHORD_MENAGERIE"
        robots[name] = dict(
            description=description,
            dependency=dependency,
            tabletop=name in TABLETOP_ROBOTS,
            bundled=False,
        )
    templates = {}
    for name in TEMPLATES:
        spec = scene_spec(name, require_task=True)
        templates[name] = dict(
            stage=spec["stage"], robot=spec.get("robot", "none"), task=spec["task"]["type"]
        )
    return {
        "objects": objects,
        "robots": robots,
        "stages": STAGES.copy(),
        "fixtures": FIXTURES.copy(),
        "materials": {
            name: dict(friction=friction, time_constant=time, damping_ratio=damping)
            for name, (friction, time, damping) in MATERIALS.items()
        },
        "tasks": TASKS.copy(),
        "templates": templates,
    }


def _portable(scene: str | dict) -> str:
    return scene_xml(scene, mesh_dir="../meshes")


def _license() -> str:
    try:
        notice = distribution("robochord").read_text("licenses/LICENSE")
    except PackageNotFoundError:
        notice = None
    return notice or (_ROOT.parents[2] / "LICENSE").read_text(encoding="utf-8")


def export_library(directory: str | Path) -> Path:
    """Write a complete offline pack into a new or empty directory."""
    destination = export_assets(directory)
    index = library()
    (destination / "library.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (destination / "LIBRARY.md").write_text(_GUIDE, encoding="utf-8", newline="\n")
    (destination / "LICENSE").write_text(_license(), encoding="utf-8", newline="\n")
    templates = destination / "templates"
    templates.mkdir()
    workflows = destination / "workflows"
    workflows.mkdir()
    scenes = destination / "scenes"
    for name in TEMPLATES:
        template = _ROOT / "templates" / f"{name}.yaml"
        shutil.copyfile(template, templates / template.name)
        workflow = (
            "model: {provider: demo}\nharness: {type: stepwise}\n"
            "evaluation: {seed: 7, max_steps: 60}\n"
            "environment:\n  backend: scene\n  rgb: false\n  scene:\n"
            + indent(template.read_text(encoding="utf-8"), "    ")
        )
        (workflows / template.name).write_text(workflow, encoding="utf-8", newline="\n")
        (scenes / f"{name}.xml").write_text(_portable(name), encoding="utf-8", newline="\n")
    for name in STAGES:
        (scenes / f"stage-{name}.xml").write_text(
            _portable({"stage": name}), encoding="utf-8", newline="\n"
        )
    (scenes / "gantry.xml").write_text(
        _portable({"stage": "workbench", "robot": "gantry"}), encoding="utf-8", newline="\n"
    )
    return destination
