"""Build editable MuJoCo scenes from data. Validation never starts a simulator."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Container
from copy import deepcopy
from dataclasses import replace

import yaml

from .._schema import _section, _string
from ..contracts import State
from ..validation import finite_json
from . import _MESHES, _ROOT, _place, _vec, _xml, get_object, list_objects
from .fixtures import FIXTURES, add_fixture
from .gantry import add_gantry
from .stages import STAGES, add_stage

# Sliding friction, contact time constant (s), damping ratio. Illustrative, not measured.
MATERIALS = {
    "wood": (0.55, 0.008, 1.0),
    "rubber": (1.45, 0.012, 0.65),
    "steel": (0.32, 0.005, 1.0),
    "polymer": (0.70, 0.006, 1.0),
    "felt": (0.95, 0.016, 1.0),
    "ice": (0.045, 0.005, 1.0),
}
# Full dimensions (m), mass (kg), primitive type, RGB.
PARTS = {
    "cube": ((0.054, 0.054, 0.054), 0.085, "box", ".91 .32 .16"),
    "brick": ((0.098, 0.082, 0.044), 0.21, "box", ".07 .43 .6"),
    "puck": ((0.074, 0.074, 0.038), 0.09, "cylinder", ".83 .32 .17"),
    "peg": ((0.04, 0.04, 0.10), 0.08, "cylinder", ".92 .57 .1"),
}
TASKS = {
    "push": "Slide an object along the table to its target.",
    "pick-place": "Lift an object and set it down at its target.",
    "stack": "Place an object on a second movable object.",
    "insert": "Seat a vertical peg inside a square socket.",
    "sort": "Lift each named item and place it in its assigned zone.",
    "actuate": "Drive a fixture joint to a fraction of its travel.",
}
TEMPLATES = tuple(sorted(p.stem for p in (_ROOT / "templates").glob("*.yaml")))


def dimensions(kind: str) -> tuple[float, float, float]:
    return PARTS[kind][0] if kind in PARTS else get_object(kind).size


def _choice(value: object, options: Container[str], key: str) -> str:
    if not isinstance(value, str) or value not in options:
        raise ValueError(f"Unknown {key}: {value!r}")
    return value


def _number(x: object) -> bool:
    return isinstance(x, (float, int)) and not isinstance(x, bool) and abs(x) < 1e6


def _xy(pair: object) -> None:
    if not isinstance(pair, list) or len(pair) != 2 or not all(map(_number, pair)):
        raise ValueError("Expected a finite [x, y] pair in metres")
    if abs(pair[0]) > 0.55 or abs(pair[1]) > 0.36:
        raise ValueError("XY position is outside the work surface")


def _check_task(task: State, objects: dict[str, str], fixtures: set[str]) -> None:
    if not isinstance(task, dict):
        raise ValueError("Expected a scene task mapping")
    kind = _choice(task.get("type"), TASKS, "scene task")
    if kind == "actuate":
        _section(task, "task", "type fixture fraction")
        _choice(task["fixture"], fixtures, "fixture instance")
        if not _number(task["fraction"]) or not 0 <= task["fraction"] <= 1:
            raise ValueError("Expected a joint fraction between 0 and 1")
    elif kind == "stack":
        _section(task, "task", "type item support")
        _choice(task["item"], objects, "stack item")
        _choice(task["support"], objects, "stack support")
        if task["item"] == task["support"]:
            raise ValueError("Select two different bodies for a stack")
    else:
        _section(task, "task", "type targets")
        targets = task["targets"]
        if not isinstance(targets, dict) or (
            len(targets) < 2 if kind == "sort" else len(targets) != 1
        ):
            raise ValueError("Provide one target, or at least two for sorting")
        for name, pair in targets.items():
            _choice(name, objects, "target object")
            _xy(pair)
            if kind == "insert" and objects[name] != "peg":
                raise ValueError("Insertion requires a peg")


def scene_spec(scene: str | State, *, require_task: bool = False) -> State:
    """Return an independent validated specification from a template ID or inline mapping."""
    if isinstance(scene, str):
        _choice(scene, TEMPLATES, "scene template")
        scene = yaml.safe_load((_ROOT / "templates" / f"{scene}.yaml").read_text(encoding="utf-8"))
    if not isinstance(scene, dict):
        raise ValueError("Expected a scene mapping or template name")
    finite_json(scene)
    _section(scene, "scene", "stage", "robot surface objects fixtures task camera")
    _choice(scene["stage"], STAGES, "stage")
    _choice(scene.get("surface", "wood"), MATERIALS, "surface")
    _choice(scene.get("camera", "detail"), ("overview", "top", "detail"), "camera")
    robot = scene.get("robot", "none")
    if robot not in ("none", "gantry"):
        from .robots import TABLETOP_ROBOTS

        _choice(robot, TABLETOP_ROBOTS, "tabletop robot")
    objects: dict[str, str] = {}
    fixtures: set[str] = set()
    for key in ("objects", "fixtures"):
        if not isinstance(scene.get(key, []), list):
            raise ValueError(f"Expected a list of {key}")
        for entry in scene.get(key, []):
            extras = " material mass" if key == "objects" else ""
            _section(entry, key, "name asset xy", "yaw" + extras)
            name = _string(entry["name"], "instance name")
            if not re.fullmatch("[a-z][a-z0-9-]{0,47}", name) or name in (
                *objects,
                *fixtures,
                "world",
                "gantry",
                "wrist",
                "front",
                "rear",
                "socket",
            ):
                raise ValueError(f"Invalid or duplicate instance name: {name}")
            _xy(entry["xy"])
            if not _number(entry.get("yaw", 0)):
                raise ValueError("Expected yaw in radians")
            if key == "fixtures":
                _choice(entry["asset"], FIXTURES, "fixture")
                fixtures.add(name)
                continue
            kinds = (*PARTS, *(obj.name for obj in list_objects()))
            objects[name] = _choice(entry["asset"], kinds, "object")
            _choice(entry.get("material", "polymer"), MATERIALS, "material")
            if "mass" in entry and (not _number(entry["mass"]) or entry["mass"] <= 0):
                raise ValueError("Expected positive mass in kg")
    if "task" in scene or require_task:
        _check_task(scene.get("task", {}), objects, fixtures)
    if require_task and robot == "none" and not fixtures:
        raise ValueError("A scene workflow requires a robot or actuated fixture")
    return deepcopy(scene)


def _material(geom: ET.Element, key: str) -> None:
    friction, time, damping = MATERIALS[key]
    geom.set("friction", _vec(friction, 0.005, 0.0001))
    geom.set("solref", _vec(time, damping))


def _object(root: ET.Element, world: ET.Element, entry: State, base: str) -> None:
    name, kind = entry["name"], entry["asset"]
    x, y, z = dimensions(kind)
    pos = (*entry["xy"], z / 2 + 0.002)
    if kind in PARTS:
        _, mass, shape, color = PARTS[kind]
        body = ET.SubElement(world, "body", name=name, pos=_vec(*pos))
        ET.SubElement(body, "freejoint")
        size = _vec(x / 2, y / 2, z / 2) if shape == "box" else _vec(x / 2, z / 2)
        contact = ET.SubElement(
            body,
            "geom",
            type=shape,
            size=size,
            rgba=color + " 1",
            mass=str(entry.get("mass", mass)),
        )
    else:
        obj = get_object(kind)
        if "mass" in entry:
            obj = replace(obj, mass=entry["mass"])
        body = _place(root, obj, name, pos, base)
        contact = body.findall("geom")[-1]
    body.set("euler", _vec(0, 0, entry.get("yaw", 0)))
    _material(contact, entry.get("material", "polymer"))


def _targets(world: ET.Element, task: State) -> None:
    for i, (name, (x, y)) in enumerate(task.get("targets", {}).items()):
        if task["type"] == "insert":
            socket = ET.SubElement(world, "body", name="socket", pos=_vec(x, y, 0))
            for side in (-1, 1):
                for dx, dy, sx, sy in ((0.035, 0, 0.009, 0.044), (0, 0.035, 0.026, 0.009)):
                    ET.SubElement(
                        socket,
                        "geom",
                        type="box",
                        size=_vec(sx, sy, 0.012),
                        pos=_vec(side * dx, side * dy, 0.012),
                        rgba=".1 .38 .5 1",
                    )
        else:
            color = ".04 .64 .43 .57" if i % 2 == 0 else ".52 .32 .84 .57"
            ET.SubElement(
                world,
                "site",
                name=f"goal_{name}",
                type="cylinder",
                pos=_vec(x, y, 0.0002),
                size=".055 .0002",
                rgba=color,
            )


def scene_xml(scene: str | State, *, mesh_dir: str = _MESHES) -> str:
    """Compose a MuJoCo model. Use scene_spec() to edit one of the supplied templates."""
    spec = scene_spec(scene)
    root = ET.Element("mujoco", model=spec["stage"])
    ET.SubElement(root, "compiler", angle="radian")
    option = ET.SubElement(
        root, "option", timestep=".002", integrator="implicitfast", cone="elliptic", impratio="8"
    )
    # Resolve multiple support points on flat cylinder bases to avoid rocking at rest.
    ET.SubElement(option, "flag", multiccd="enable")
    ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(root, "actuator")
    add_stage(root, spec["stage"])
    table = world.find("geom[@name='table']")
    assert table is not None
    _material(table, spec.get("surface", "wood"))
    ET.SubElement(
        world,
        "camera",
        name="detail",
        pos=".40 -.90 .59",
        xyaxes=".90 .40 0 -.212 .477 1",
        fovy="30",
    )
    for entry in spec.get("objects", []):
        _object(root, world, entry, mesh_dir)
    for entry in spec.get("fixtures", []):
        add_fixture(
            root,
            entry["asset"],
            name=entry["name"],
            position=(*entry["xy"], 0.0),
            yaw=entry.get("yaw", 0.0),
        )
    _targets(world, spec.get("task", {}))
    robot = spec.get("robot", "none")
    if robot == "gantry":
        add_gantry(root)
        refs = {j.get("name"): j.get("ref", "0") for j in root.iter("joint")}
        controls = " ".join(refs[a.get("joint")] for a in root.findall("actuator/position"))
        ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="home", ctrl=controls)
    elif robot != "none":
        from .robots import ROBOT_MOUNTS, add_robot

        position, yaw = ROBOT_MOUNTS[robot]
        add_robot(root, robot, position=position, yaw=yaw)
    return _xml(root)
