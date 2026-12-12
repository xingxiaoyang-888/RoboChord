"""Original single-joint tabletop fixtures for MuJoCo. All face local -Y."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

FIXTURES = {
    "drawer": "A sliding drawer with an open storage tray and a horizontal pull.",
    "cabinet": "A two-shelf cabinet with a hinged door and a vertical pull.",
    "faucet": "A sink with a swivelling valve lever. No fluid simulation.",
    "switch": "A rocker switch with green and orange position markers.",
}

_Vec = tuple[float, float, float]
_INK = ".09 .13 .18 1"
_BLUE = ".15 .35 .44 1"
_CREAM = ".94 .87 .73 1"
_WOOD = ".71 .44 .25 1"
_BRASS = ".94 .68 .31 1"
_STEEL = ".61 .70 .76 1"
_WHITE = ".92 .94 .94 1"


def _mm(*values: float) -> str:
    """Use millimetres for the part drawings and convert to SI once."""
    return " ".join(f"{v / 1000:g}" for v in values)


def _box(body: ET.Element, color: str, center: _Vec, spans: _Vec) -> None:
    size = _mm(*(v / 2 for v in spans))
    ET.SubElement(body, "geom", type="box", rgba=color, pos=_mm(*center), size=size)


def _rod(body: ET.Element, color: str, a: _Vec, b: _Vec, radius: float) -> None:
    ET.SubElement(body, "geom", type="cylinder", rgba=color, fromto=_mm(*a, *b), size=_mm(radius))


def _motion(
    base: ET.Element,
    actuators: ET.Element,
    origin: _Vec,
    handle: _Vec,
    axis: str,
    travel: float,
    kp: float,
    damping: float,
    *,
    joint: str = "hinge",
) -> ET.Element:
    name = base.attrib["name"]
    limits = f"0 {travel}"
    part = ET.SubElement(base, "body", name=f"{name}_moving", pos=_mm(*origin))
    # Joint damping is implicit under MuJoCo's Euler integrator, even for the light rocker.
    ET.SubElement(
        part,
        "joint",
        name=f"{name}_joint",
        type=joint,
        axis=axis,
        damping=str(damping),
        limited="true",
        range=limits,
    )
    ET.SubElement(
        part, "site", name=f"{name}_handle", pos=_mm(*handle), size=".003", rgba="0 0 0 0"
    )
    ET.SubElement(
        actuators,
        "position",
        name=f"{name}_drive",
        joint=f"{name}_joint",
        kp=str(kp),
        ctrllimited="true",
        ctrlrange=limits,
    )
    return part


def _drawer(base: ET.Element, actuators: ET.Element) -> None:
    for z in (5, 110):
        _box(base, _WOOD, (0, 0, z), (240, 180, 10))
    for x in (-115, 115):
        _box(base, _WOOD, (x, 0, 57.5), (10, 180, 95))
    _box(base, _INK, (0, 85, 57.5), (220, 10, 95))
    tray = _motion(
        base, actuators, (0, 0, 0), (0, -114, 58), "0 -1 0", 0.13, 210, 35, joint="slide"
    )
    _box(tray, _BLUE, (0, -85, 57.5), (214, 10, 89))
    _box(tray, _CREAM, (0, -2.5, 17), (214, 155, 8))
    _box(tray, _WOOD, (0, 71, 55), (214, 8, 68))
    for side in (-1, 1):
        _box(tray, _WOOD, (103 * side, -6.5, 55), (8, 147, 68))
        _rod(tray, _BRASS, (36 * side, -90, 58), (36 * side, -114, 58), 4)
    _rod(tray, _BRASS, (-48, -114, 58), (48, -114, 58), 5)


def _cabinet(base: ET.Element, actuators: ET.Element) -> None:
    for z in (5, 240):
        _box(base, _BLUE, (0, 8, z), (220, 144, 10))
    for x in (-105, 105):
        _box(base, _BLUE, (x, 8, 122.5), (10, 144, 225))
    _box(base, _CREAM, (0, 76, 122.5), (200, 8, 225))
    _box(base, _WOOD, (0, 4, 122.5), (200, 136, 8))
    for z in (40, 205):
        _box(base, _BLUE, (-107, -72, z), (5, 16, 20))
        _rod(base, _BRASS, (-107, -80, z - 12), (-107, -80, z + 12), 2.5)
    door = _motion(
        base, actuators, (-104, -80, 0), (183, -22, 122), "0 0 -1", math.pi / 2, 5, 0.72
    )
    _box(door, _CREAM, (104, 6, 122.5), (208, 8, 237))
    for x in (10, 198):
        _box(door, _WOOD, (x, 1, 122.5), (20, 2, 237))
    for z in (14, 231):
        _box(door, _WOOD, (104, 1, z), (168, 2, 20))
    for z in (85, 159):
        _rod(door, _BRASS, (183, 2, z), (183, -22, z), 4)
    _rod(door, _INK, (183, -22, 72), (183, -22, 172), 5)


def _faucet(base: ET.Element, actuators: ET.Element) -> None:
    _box(base, _WHITE, (0, 0, 5), (160, 180, 10))
    for x in (-75, 75):
        _box(base, _WHITE, (x, -25, 24), (10, 130, 28))
    for y in (-85, 35):
        _box(base, _WHITE, (0, y, 24), (140, 10, 28))
    _rod(base, _STEEL, (0, -25, 10), (0, -25, 12), 16)
    _rod(base, _INK, (0, -25, 12), (0, -25, 12.5), 10)
    _rod(base, _INK, (0, 60, 10), (0, 60, 16), 22)
    _rod(base, _STEEL, (0, 60, 16), (0, 60, 94), 16)
    _rod(base, _STEEL, (0, 60, 121), (0, 60, 171), 10)
    last: _Vec = (0, 60, 171)
    for i in range(1, 9):
        angle = math.pi * i / 8
        point: _Vec = (0, 12 + 48 * math.cos(angle), 171 + 48 * math.sin(angle))
        ET.SubElement(
            base, "geom", type="capsule", rgba=_STEEL, fromto=_mm(*last, *point), size=".010"
        )
        last = point
    _rod(base, _INK, (0, -36, 171), (0, -36, 154), 12)
    tap = _motion(base, actuators, (0, 60, 107), (60, 0, 0), "0 0 -1", math.pi / 2, 0.10, 0.006)
    _rod(tap, _INK, (0, 0, -11), (0, 0, 11), 19)
    _rod(tap, _BRASS, (18, 0, 0), (70, 0, 0), 6)


def _switch(base: ET.Element, actuators: ET.Element) -> None:
    _box(base, _INK, (0, 0, 8), (120, 140, 16))
    _box(base, _CREAM, (0, 0, 18), (114, 134, 4))
    _box(base, _INK, (0, 0, 21), (74, 85, 2))
    for y in (-55, 55):
        _rod(base, _STEEL, (0, y, 20), (0, y, 21), 4)
    for x in (-34, 34):
        _box(base, _INK, (x, 0, 31), (6, 18, 18))
    rocker = _motion(base, actuators, (0, 0, 37), (0, -22, 7), "1 0 0", 0.5, 0.5, 0.021)
    rocker.set("euler", "-.25 0 0")
    _box(rocker, _BLUE, (0, 0, 0), (60, 68, 12))
    _box(rocker, ".23 .82 .58 1", (0, -22, 7), (32, 6, 2))
    _box(rocker, ".99 .45 .21 1", (0, 22, 7), (32, 6, 2))


def add_fixture(
    root: ET.Element,
    kind: str,
    *,
    name: str,
    position: _Vec,
    yaw: float = 0.0,
) -> ET.Element:
    """Place a fixture by the center of its footprint in a radian MJCF model.

    Set the position actuator to zero to close or to its upper limit to open.
    The drawer uses metres and the three hinges use radians.
    """
    builders = {"drawer": _drawer, "cabinet": _cabinet, "faucet": _faucet, "switch": _switch}
    if kind not in builders:
        raise KeyError(f"Unknown fixture {kind!r}. Choose from {', '.join(FIXTURES)}")
    if root.find("compiler[@angle='radian']") is None:
        raise ValueError("Fixtures require a radian MJCF model")
    if not name.strip() or any(
        b.get("name") in {name, f"{name}_moving"} for b in root.iter("body")
    ):
        raise ValueError("Provide a nonempty, unique fixture name")
    if len(position) != 3 or not all(map(math.isfinite, (*position, yaw))):
        raise ValueError("Expected finite XYZ coordinates and yaw")
    world = root.find("worldbody")
    if world is None:
        raise ValueError("Expected a worldbody in the MJCF model")
    actuators = root.find("actuator")
    if actuators is None:
        actuators = ET.SubElement(root, "actuator")
    base = ET.SubElement(
        world, "body", name=name, pos=" ".join(map(str, position)), euler=f"0 0 {yaw}"
    )
    builders[kind](base, actuators)
    return base
