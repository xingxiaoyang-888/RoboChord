"""Offline tabletop objects and portable MuJoCo / URDF scene export."""

from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_CATALOG = json.loads((_ROOT / "catalog.json").read_text(encoding="utf-8"))
_FRICTION = str(_CATALOG["friction"])
_CONTACT = f"{_FRICTION} .005 .0001"
_MESHES = (_ROOT / "meshes").as_posix()


def _vec(*values: float) -> str:
    return " ".join(f"{n:.10g}" for n in values)


def _xml(root: ET.Element) -> str:
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


@dataclass(frozen=True)
class SimObject:
    """A centered Z-up mesh. Size gives full X/Y/Z spans in metres, mass in kg."""

    name: str
    size: tuple[float, float, float]
    mass: float
    collision: str

    @property
    def mjcf(self) -> str:
        """A free body named 'object' on a plane, for MjModel.from_xml_string."""
        return _scene((self,), _MESHES)

    def add_to(
        self, model: ET.Element, *, name: str, position: tuple[float, float, float]
    ) -> ET.Element:
        """Insert a free body into an MJCF tree at a center position in metres.

        The returned body can be rotated or otherwise edited before compilation.
        Shared meshes and materials are registered once per scene.
        """
        if model.tag != "mujoco":
            raise ValueError("Expected an MJCF <mujoco> root")
        if not name.strip() or any(body.get("name") == name for body in model.iter("body")):
            raise ValueError("Provide a nonempty, unique body name")
        if len(position) != 3 or not all(map(math.isfinite, position)):
            raise ValueError("Expected three finite coordinates")
        return _place(model, self, name, position, _MESHES)

    @property
    def _inertia(self) -> tuple[float, float, float]:
        x, y, z = self.size
        m = self.mass / 12
        if self.collision == "cylinder":
            r = min(x, y) / 2
            side = m * (3 * r**2 + z**2)
            return side, side, 6 * m * r**2
        return m * (y**2 + z**2), m * (x**2 + z**2), m * (x**2 + y**2)


_OBJECTS = {
    item["name"]: SimObject(item["name"], tuple(item["size"]), item["mass"], item["collision"])
    for item in _CATALOG["objects"]
}


def list_objects() -> tuple[SimObject, ...]:
    """List the objects in catalog order without loading a simulator."""
    return tuple(_OBJECTS.values())


def get_object(name: str) -> SimObject:
    """Look up a bundled object by its catalog name."""
    if name not in _OBJECTS:
        raise KeyError(f"Unknown object {name!r}. Choose from {', '.join(_OBJECTS)}")
    return _OBJECTS[name]


def _section(model: ET.Element, tag: str) -> ET.Element:
    existing = model.find(tag)
    return existing if existing is not None else ET.SubElement(model, tag)


def _place(
    model: ET.Element,
    obj: SimObject,
    name: str,
    position: tuple[float, float, float],
    base: str,
) -> ET.Element:
    asset = _section(model, "asset")
    mesh = f"rc_food_{obj.name}"
    resources = (
        ("texture", dict(type="2d", name="rc_food_palette", file=f"{base}/colormap.png")),
        ("material", dict(name="rc_food_paint", texture="rc_food_palette", specular=".12")),
        ("mesh", dict(name=mesh, file=f"{base}/{obj.name}.obj", inertia="convex")),
    )
    for tag, attrs in resources:
        existing = asset.find(f"{tag}[@name='{attrs['name']}']")
        if existing is None:
            ET.SubElement(asset, tag, attrs)
        elif existing.attrib != attrs:
            raise ValueError(f"Conflicting MJCF resource: {attrs['name']}")
    world = _section(model, "worldbody")
    body = ET.SubElement(world, "body", name=name, pos=_vec(*position))
    x, y, z = obj.size
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body, "inertial", pos="0 0 0", mass=str(obj.mass), diaginertia=_vec(*obj._inertia)
    )
    ET.SubElement(
        body,
        "geom",
        type="mesh",
        mesh=mesh,
        material="rc_food_paint",
        contype="0",
        conaffinity="0",
        group="2",
        mass="0",
    )
    geom = ET.SubElement(body, "geom", rgba="0 0 0 0", friction=_CONTACT)
    if obj.collision == "convex":
        geom.attrib.update(type="mesh", mesh=mesh)
    elif obj.collision == "cylinder":
        geom.attrib.update(type="cylinder", size=_vec(min(x, y) / 2, z / 2))
    else:
        geom.attrib.update(type="box", size=_vec(x / 2, y / 2, z / 2))
    return body


def _scene(objects: tuple[SimObject, ...], base: str) -> str:
    single = len(objects) == 1
    model = ET.Element("mujoco", model=objects[0].name if single else "groceries")
    visual = ET.SubElement(model, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="800")
    ET.SubElement(
        visual, "headlight", ambient=".53 .53 .55", diffuse=".32 .32 .32", specular=".08 .08 .08"
    )
    ET.SubElement(model, "asset")
    world = ET.SubElement(model, "worldbody")
    ET.SubElement(
        world,
        "light",
        directional="true",
        dir=".35 .32 -1",
        diffuse=".34 .32 .30",
        specular=".14 .14 .14",
    )
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 .05",
        rgba=".89 .89 .89 1",
        friction=_CONTACT,
    )
    if not single:
        ET.SubElement(
            world,
            "camera",
            name="shelf",
            pos="0 -.81 .9",
            xyaxes="1 0 0 0 .84 .81",
            orthographic="true",
            fovy=".54",
        )
    for i, obj in enumerate(objects):
        x, y = (0.0, 0.0) if single else ((i % 4 - 1.5) * 0.18, (1 - i // 4) * 0.19)
        position = (x, y, obj.size[2] / 2 + 0.002)
        body = _place(model, obj, "object" if single else obj.name, position, base)
        if not single and obj.collision == "box":
            body.set("euler", "0 0 -15" if i % 4 == 0 else "0 0 15")
    return _xml(model)


def _urdf(obj: SimObject, base: str) -> str:
    robot = ET.Element("robot", name=obj.name)
    link = ET.SubElement(robot, "link", name="object")
    ET.SubElement(ET.SubElement(link, "contact"), "lateral_friction", value=_FRICTION)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value=str(obj.mass))
    a, b, c = map(str, obj._inertia)
    ET.SubElement(inertial, "inertia", ixx=a, iyy=b, izz=c, ixy="0", ixz="0", iyz="0")
    mesh = f"{base}/{obj.name}.obj"
    visual = ET.SubElement(link, "visual")
    ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=mesh)
    material = ET.SubElement(visual, "material", name="paint")
    ET.SubElement(material, "color", rgba="1 1 1 1")
    ET.SubElement(material, "texture", filename=f"{base}/colormap.png")
    geometry = ET.SubElement(ET.SubElement(link, "collision"), "geometry")
    x, y, z = obj.size
    if obj.collision == "convex":
        ET.SubElement(geometry, "mesh", filename=mesh)
    elif obj.collision == "cylinder":
        ET.SubElement(geometry, "cylinder", radius=str(min(x, y) / 2), length=str(z))
    else:
        ET.SubElement(geometry, "box", size=_vec(x, y, z))
    return _xml(robot)


def export_assets(directory: str | Path) -> Path:
    """Write a movable collection of scenes, objects, meshes and source notices."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"Choose an empty directory for asset export: {target}")
    for name in ("README.md", "catalog.json", "LICENSE-Kenney.txt"):
        shutil.copyfile(_ROOT / name, target / name)
    shutil.copytree(_ROOT / "meshes", target / "meshes")
    for obj in list_objects():
        folder = target / "objects" / obj.name
        folder.mkdir(parents=True)
        (folder / f"{obj.name}.xml").write_text(
            _scene((obj,), "../../meshes"), encoding="utf-8", newline="\n"
        )
        (folder / f"{obj.name}.urdf").write_text(
            _urdf(obj, "../../meshes"), encoding="utf-8", newline="\n"
        )
    scenes = target / "scenes"
    scenes.mkdir()
    (scenes / "groceries.xml").write_text(
        _scene(list_objects(), "../meshes"), encoding="utf-8", newline="\n"
    )
    return target
