"""Procedural MuJoCo rooms with a shared, unobstructed tabletop coordinate frame."""

from __future__ import annotations

import xml.etree.ElementTree as ET

STAGES = {
    "workbench": "Workshop bench with steel rails and a parts rack.",
    "kitchen": "Kitchen island beside a stove and a bank of cabinets.",
    "office": "Writing desk facing a computer workstation and bookshelves.",
    "warehouse": "Packing table between pallet racks and a marked aisle.",
}

_Point = tuple[float, float, float]
_STEEL = "42596d"
_ALLOY = "a5b4bd"
_DARK = "263444"
_OAK = "c88d56"
_WHITE = "f5f2e8"


def _rgba(hex_color: str) -> str:
    return " ".join(f"{v / 255:.4f}" for v in bytes.fromhex(hex_color)) + " 1"


def _xyz(v: _Point) -> str:
    return " ".join(f"{n:.6g}" for n in v)


class _Room:
    """Decorative shapes use full dimensions in metres. Only the table and floor collide."""

    def __init__(self, world: ET.Element) -> None:
        self.world = world

    def box(self, pos: _Point, dims: _Point, color: str) -> None:
        x, y, z = dims
        self._shape("box", pos, _xyz((x / 2, y / 2, z / 2)), color)

    def cylinder(self, pos: _Point, radius: float, height: float, color: str) -> None:
        self._shape("cylinder", pos, f"{radius} {height / 2}", color)

    def _shape(self, kind: str, pos: _Point, size: str, color: str) -> None:
        ET.SubElement(
            self.world,
            "geom",
            type=kind,
            pos=_xyz(pos),
            size=size,
            rgba=_rgba(color),
            contype="0",
            conaffinity="0",
            group="2",
        )

    def table(self, color: str, frame: str) -> None:
        ET.SubElement(
            self.world,
            "geom",
            name="table",
            type="box",
            size=".6 .4 .025",
            pos="0 0 -.025",
            rgba=_rgba(color),
            friction=".7 .005 .0001",
        )
        self.box((0, 0, -0.089), (1.146, 0.744, 0.078), frame)
        for x in (-0.536, 0.536):
            for y in (-0.328, 0.328):
                self.box((x, y, -0.427), (0.065, 0.065, 0.598), frame)
                self.box((x, y, -0.743), (0.076, 0.076, 0.034), _DARK)

    def drawers(self, x: float, y: float, width: float, color: str) -> None:
        for z in (-0.165, -0.385, -0.605):
            self.box((x, y, z), (width, 0.40, 0.213), color)
            self.box((x, y - 0.21, z + 0.055), (0.14, 0.024, 0.016), _ALLOY)


def _workbench(r: _Room) -> None:
    r.table("cbd6dc", _STEEL)
    r.drawers(-0.32, -0.14, 0.34, "3c6e8b")
    for x in (-0.536, 0.536):
        r.box((x, 0, -0.57), (0.04, 0.61, 0.06), _STEEL)
    # Parts bins, retaining lips and white inventory labels.
    r.box((-0.55, 0.96, -0.18), (2.75, 0.05, 1.16), _STEEL)
    for row, z in enumerate((-0.45, -0.21, 0.03)):
        r.box((-0.55, 0.795, z), (2.75, 0.32, 0.024), _ALLOY)
        for i in range(9):
            if row == 2 and 2 <= i <= 6:
                continue
            x = -1.75 + 0.3 * i
            color = ("547eaa", "d78842", "708e9c")[(i // 3 + row) % 3]
            r.box((x, 0.78, z + 0.088), (0.265, 0.25, 0.152), color)
            r.box((x, 0.78, z + 0.16), (0.278, 0.264, 0.019), color)
            r.box((x, 0.653, z + 0.087), (0.10, 0.006, 0.041), _WHITE)
    for x in (-1.92, 0.81):
        r.box((x, 0.65, -0.18), (0.035, 0.035, 1.16), _STEEL)
    # Stacked wire reels flank a benchtop meter.
    r.box((-0.56, 0.788, 0.171), (0.478, 0.231, 0.257), "d2dedf")
    r.box((-0.62, 0.669, 0.176), (0.306, 0.012, 0.181), _DARK)
    for i in range(5):
        r.box((-0.735 + i * 0.052, 0.66, 0.146), (0.03, 0.006, 0.028 + i * 0.011), "5fbdbe")
    for z in (0.115, 0.17, 0.225):
        r.box((-0.396, 0.657, z), (0.069, 0.034, 0.026), _STEEL)
    for x, col in ((-1.022, "cd743f"), (-0.09, "49818b")):
        for h in (0.043, 0.148):
            r.cylinder((x, 0.779, h + 0.0525), 0.083, 0.084, col)
            for dz in (0.006, 0.099):
                r.cylinder((x, 0.779, h + dz), 0.103, 0.012, _DARK)
        r.cylinder((x, 0.779, 0.254), 0.027, 0.006, _ALLOY)


def _kitchen(r: _Room) -> None:
    r.table("f1e5cf", "578178")
    r.box((0, 0, -0.405), (1.143, 0.731, 0.665), "578178")
    for x in (-0.42, -0.14, 0.14, 0.42):
        r.box((x, -0.368, -0.4), (0.271, 0.018, 0.586), "80a39a")
        r.box((x, -0.388, -0.163), (0.12, 0.023, 0.014), "c3925b")
    r.box((-0.62, 1.1, 0.067), (2.56, 0.04, 1.64), "e1e7e4")
    for i in range(4):
        r.box((-0.62, 1.078, 0.12 * (i + 1)), (2.56, 0.005, 0.004), "a3b9b8")
    for i in range(10):
        r.box((-1.78 + 0.256 * i, 1.078, 0.3), (0.004, 0.005, 0.595), "a3b9b8")
    for x in (-1.67, -1.25, -0.83, -0.41, 0.01, 0.43):
        r.drawers(x, 0.85, 0.412, "80a39a")
    r.box((-0.62, 0.85, -0.023), (2.56, 0.463, 0.060), _OAK)
    # Inset cooktop and four hot plates, covered pot and side handles.
    r.box((-0.57, 0.85, 0.012), (0.58, 0.383, 0.01), _DARK)
    for x in (-0.705, -0.435):
        for y in (0.76, 0.94):
            r.cylinder((x, y, 0.019), 0.076, 0.005, _ALLOY)
            r.cylinder((x, y, 0.022), 0.071, 0.004, _DARK)
    r.box((-0.705, 0.76, 0.094), (0.25, 0.03, 0.018), _DARK)
    r.cylinder((-0.705, 0.76, 0.078), 0.088, 0.108, "bf6143")
    r.cylinder((-0.705, 0.76, 0.136), 0.092, 0.010, _WHITE)
    r.cylinder((-0.705, 0.76, 0.151), 0.023, 0.020, _DARK)
    for i in range(5):
        r.cylinder((-1.23, 0.854, 0.012 + i * 0.019), 0.108, 0.01, "9baeb0")
        r.cylinder((-1.23, 0.854, 0.021 + i * 0.019), 0.121, 0.012, _WHITE)
    for i, h in enumerate((0.18, 0.145, 0.105)):
        x = -0.075 + i * 0.122
        r.cylinder((x, 0.862, 0.007 + h / 2), 0.051, h, _WHITE)
        r.cylinder((x, 0.862, 0.014 + h), 0.054, 0.014, _OAK)


def _office(r: _Room) -> None:
    r.table("e6c399", _DARK)
    r.drawers(0.34, -0.14, 0.302, "d6dcd9")
    r.box((-0.5, 0.929, -0.355), (2.62, 0.054, 0.81), _STEEL)
    r.box((-0.5, 0.798, 0.015), (2.62, 0.42, 0.055), _OAK)
    r.box((-0.56, 0.84, 0.051), (0.25, 0.13, 0.017), _DARK)
    r.box((-0.56, 0.86, 0.17), (0.056, 0.033, 0.23), _STEEL)
    r.box((-0.56, 0.83, 0.292), (0.592, 0.049, 0.345), _DARK)
    r.box((-0.56, 0.804, 0.297), (0.569, 0.005, 0.307), "5e95ad")
    r.box((-0.56, 0.68, 0.051), (0.36, 0.13, 0.016), _DARK)
    for i in range(5):
        r.box((-0.56, 0.634 + i * 0.023, 0.061), (0.335, 0.018, 0.006), _ALLOY)
    r.cylinder((-0.14, 0.82, 0.107), 0.064, 0.13, "ac6954")
    r.cylinder((-0.14, 0.82, 0.17), 0.073, 0.026, "cf8564")
    r.cylinder((-0.14, 0.82, 0.184), 0.062, 0.003, "534637")
    for pos, size in [
        ((-0.14, 0.82, 0.23), ".041 .04 .12"),
        ((-0.115, 0.795, 0.270), ".058 .023 .023"),
        ((-0.066, 0.795, 0.30), ".024 .024 .054"),
        ((-0.171, 0.82, 0.242), ".058 .025 .025"),
        ((-0.21, 0.82, 0.266), ".024 .024 .047"),
    ]:
        r._shape("ellipsoid", pos, size, "487b57")
    for x in (-1.51, 0.33):
        r.box((x, 0.84, 0.057), (0.52, 0.251, 0.029), "85624a")
        for i, col in enumerate(("ad5843", _WHITE, _STEEL, "d49949", "749992", _DARK, _WHITE)):
            h = 0.24 - (i % 3) * 0.018
            bx = x + i * 0.066 - 0.198
            r.box((bx, 0.84, 0.071 + h / 2), (0.061, 0.205, h), col)
            r.box((bx, 0.735, 0.16), (0.043, 0.006, 0.084), "ddd8c9")


def _warehouse(r: _Room) -> None:
    r.table("b9cbd0", _STEEL)
    for x in (-0.536, 0.536):
        r.box((x, 0, -0.585), (0.04, 0.61, 0.048), _STEEL)
        r.box((x, -0.365, -0.207), (0.067, 0.012, 0.105), "e2a332")
    for x in (-0.84, 0.84):
        r.box((x, -0.51, -0.758), (0.05, 2.25, 0.003), "f4bd41")
    for x in (-1.84, -0.635, 0.57):
        for y in (0.745, 1.25):
            r.box((x, y, 0.05), (0.059, 0.058, 1.62), "2d587c")
    for row, z in enumerate((-0.66, -0.17, 0.32)):
        r.box((-0.635, 1, z), (2.44, 0.51, 0.066), "d77938")
        for i in range(6):
            x = -1.64 + 0.40 * i
            h = 0.23 + ((row + i) % 3) * 0.062
            r.box((x, 1, z + 0.033 + h / 2), (0.323, 0.364, h), "c89a6b")
            r.box((x, 1, z + 0.035 + h), (0.043, 0.366, 0.005), "ac754f")
            r.box((x, 0.816, z + 0.033 + h / 2), (0.043, 0.006, h), "ac754f")
            r.box((x + 0.085, 0.816, z + 0.11), (0.093, 0.007, 0.065), _WHITE)


_BUILD = {"workbench": _workbench, "kitchen": _kitchen, "office": _office, "warehouse": _warehouse}


def add_stage(root: ET.Element, name: str) -> None:
    """Add a 1.20 × 0.80 m table at z=0 and two cameras to an MJCF root."""
    if name not in _BUILD:
        raise ValueError(f"Unknown stage {name!r}. Choose from {', '.join(STAGES)}")
    if root.tag != "mujoco" or root.find(".//geom[@name='table']") is not None:
        raise ValueError("Expected a MuJoCo scene without a table")
    world = root.find("worldbody")
    if world is None:
        world = ET.SubElement(root, "worldbody")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="800")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(
        visual, "headlight", ambient=".52 .525 .55", diffuse=".26 .26 .26", specular=".07 .07 .07"
    )
    ET.SubElement(
        world,
        "light",
        pos="-.6 -.66 1.5",
        directional="true",
        dir=".4 .44 -1",
        diffuse=".355 .337 .313",
        specular=".075 .075 .075",
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="1.4 -2 1.45",
        xyaxes="2 1.4 0 -1.806 2.58 5.96",
        fovy="28",
    )
    # View the workspace from below the gantry rails so the beam cannot hide an object.
    ET.SubElement(world, "camera", name="top", pos="0 0 .38", orthographic="true", fovy="1.05")
    ET.SubElement(
        world,
        "geom",
        type="plane",
        name="stage_floor",
        pos="0 0 -.76",
        size="0 0 .05",
        rgba=_rgba("b0b9ba"),
    )
    scene = _Room(world)
    scene.box((-0.66, 1.45, 0.16), (5, 0.07, 1.84), "d1dadf")
    _BUILD[name](scene)
