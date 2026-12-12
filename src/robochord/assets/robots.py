"""Load local robot models without downloading or bundling third-party files."""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import TYPE_CHECKING

from . import _section, _vec, _xml

if TYPE_CHECKING:
    import mujoco

ROBOTS = {
    "panda": "Franka Panda arm with a parallel gripper (Gymnasium-Robotics)",
    "ur5e": "UR5e arm with a tool attachment site (local MuJoCo Menagerie)",
    "shadow-hand": "Shadow Dexterous Hand with fixed forearm (Gymnasium-Robotics)",
    "fetch": "Fetch pick-and-place scene with mocap control (Gymnasium-Robotics)",
    "humanoid": "Free-standing Humanoid locomotion scene (Gymnasium)",
}
ROBOT_MOUNTS = {
    "panda": ((-0.44, 0.0, 0.0), 0.0),
    "ur5e": ((-0.44, 0.0, 0.0), 0.0),
    "shadow-hand": ((0.0, 0.32, 0.15), 0.0),
}
TABLETOP_ROBOTS = tuple(ROBOT_MOUNTS)


def _gym_envs(package: str = "gymnasium_robotics") -> Path:
    try:
        dist = distribution(package)
    except PackageNotFoundError as exc:
        raise ImportError("Install robochord[sim] to load Gymnasium robots") from exc
    return Path(str(dist.locate_file(package))) / "envs"


def _model(name: str, menagerie: str | Path | None) -> tuple[ET.Element, Path]:
    if name == "ur5e":
        checkout = menagerie or os.environ.get("ROBOCHORD_MENAGERIE")
        if not checkout:
            raise FileNotFoundError(
                "Set ROBOCHORD_MENAGERIE to a local MuJoCo Menagerie checkout containing "
                "universal_robots_ur5e/ur5e.xml"
            )
        folder = Path(checkout).expanduser().resolve() / "universal_robots_ur5e"
        return ET.parse(folder / "ur5e.xml").getroot(), folder / "assets"

    assets = _gym_envs() / "assets"
    if name == "panda":
        folder = assets / "kitchen_franka" / "franka_assets"
        model = ET.parse(folder / "assets.xml").getroot()
        model.extend(ET.parse(folder / "actuator.xml").getroot())
        ET.SubElement(model, "worldbody").extend(ET.parse(folder / "chain.xml").getroot())
        return model, folder / "meshes"

    hand = assets / "hand"
    model = ET.parse(hand / "shared.xml").getroot()
    models = ET.parse(hand / "shared_asset.xml").getroot()
    ET.SubElement(model, "asset").extend(e for e in models if e.get("type") != "skybox")
    world = ET.parse(hand / "robot.xml").getroot()
    world[0].set("pos", "0 0 0")
    ET.SubElement(model, "worldbody").extend(world)
    return model, assets / "stls" / "hand"


def add_robot(
    root: ET.Element,
    name: str,
    *,
    position: tuple[float, float, float] = (0, 0, 0),
    yaw: float = 0.0,
    menagerie: str | Path | None = None,
) -> ET.Element:
    """Mount one fixed-base robot in a radian MJCF scene. Keep original joint names."""
    if name not in TABLETOP_ROBOTS:
        raise ValueError(f"Expected a tabletop robot from {TABLETOP_ROBOTS}")
    if root.tag != "mujoco" or root.find("compiler[@angle='radian']") is None:
        raise ValueError("A <mujoco> root with <compiler angle='radian'/> is required")
    if root.find(".//body[@name='robot_mount']") is not None:
        raise ValueError("Only one robot mount is supported per scene")
    if len(position) != 3 or not all(map(math.isfinite, (*position, yaw))):
        raise ValueError("Provide three finite coordinates and a finite yaw")
    model, meshes = _model(name, menagerie)
    for mesh in model.findall("asset/mesh[@file]"):
        mesh.set("file", (meshes / mesh.attrib["file"]).as_posix())
    # Overlapping contact meshes remain active but do not obscure the visual meshes.
    for geom in model.iter("geom"):
        if geom.get("class") in {"panda_col", "robot0:DC_Hand", "collision", "eef_collision"}:
            geom.set("rgba", "0 0 0 0")
    # Keep the host scene's options, lighting, physics and cameras. Upstream keyframes
    # have a different state dimension once the scene contains other movable objects.
    for tag in ("default", "asset", "contact", "tendon", "sensor", "actuator"):
        for section in model.findall(tag):
            _section(root, tag).extend(section)
    mount = ET.SubElement(
        _section(root, "worldbody"),
        "body",
        name="robot_mount",
        pos=_vec(*position),
        euler=_vec(0, 0, yaw),
    )
    mount.extend(model.findall("worldbody/body"))
    if name == "shadow-hand" and position[2] > 0:
        # A visual support under the fixed forearm, anchored at the table plane.
        h = position[2]
        ET.SubElement(
            mount,
            "geom",
            type="cylinder",
            pos=_vec(0, -0.04, -h / 2),
            size=_vec(0.03, h / 2),
            rgba=".17 .24 .31 1",
            contype="0",
            conaffinity="0",
            mass="0",
        )
    return mount


def load_robot(name: str, *, menagerie: str | Path | None = None) -> mujoco.MjModel:
    """Compile an installed robot. Fetch and Humanoid retain their native scenes."""
    if name not in ROBOTS:
        raise KeyError(f"Unknown robot {name!r}. Choose from {', '.join(ROBOTS)}")
    import mujoco

    if name == "humanoid":
        path = _gym_envs("gymnasium") / "mujoco" / "assets" / "humanoid.xml"
        return mujoco.MjModel.from_xml_path(str(path))
    if name == "fetch":
        path = _gym_envs() / "assets" / "fetch" / "pick_and_place.xml"
        return mujoco.MjModel.from_xml_path(str(path))
    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/><option integrator="implicitfast"/></mujoco>'
    )
    add_robot(root, name, menagerie=menagerie)
    return mujoco.MjModel.from_xml_string(_xml(root))


def reset_robot(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> None:
    """Reset a standalone scene, or just the robot for a fixed-base model."""
    import mujoco

    if name not in ROBOTS:
        raise KeyError(f"Unknown robot {name!r}")
    if name in ("fetch", "humanoid"):
        mujoco.mj_resetData(model, data)
        if name == "fetch":
            # Align the arm and its welded mocap target over the existing table.
            data.joint("robot0:slide1").qpos[:] = 0.48
            data.mocap_pos[0, 1] += 0.48
            data.joint("object0:joint").qpos[:3] = (1.37, 0.74, 0.427)
    elif name == "shadow-hand":
        for i in range(model.njnt):
            if model.joint(i).name.startswith("robot0:"):
                data.joint(i).qpos[:] = 0
                data.joint(i).qvel[:] = 0
        for i in range(model.nu):
            if model.actuator(i).name.startswith("robot0:"):
                data.ctrl[i] = 0
    else:
        targets: tuple[float, ...]
        if name == "panda":
            actuators = [f"panda0_joint{i}" for i in range(1, 8)] + [
                "r_gripper_finger_joint",
                "l_gripper_finger_joint",
            ]
            targets = (0, 0, 0, -2.15, 0, 0.58, 0, 0.035, 0.035)
        else:
            actuators = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
            targets = (2.9, -1.46, 1.8, -1.91, -1.57, 0)
        for actuator, target in zip(actuators, targets, strict=True):
            drive = model.actuator(actuator)
            joint = data.joint(int(drive.trnid[0]))
            joint.qpos[:] = target
            joint.qvel[:] = 0
            data.ctrl[drive.id] = target
    mujoco.mj_forward(model, data)
