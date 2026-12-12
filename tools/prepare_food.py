"""Rebuild the bundled meshes and catalog from the original Kenney ZIP, offline."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

SHA256 = "cdad90853682499b94c9fda2f87678b24bfd8f3264e0ed323f6b6a27fd7c6f6f"
DEST = Path(__file__).resolve().parents[1] / "src" / "robochord" / "assets"
SOURCE = "Models/OBJ format/"

# Nominal width (m), mass (kg), collision proxy. These are editable simulation defaults.
OBJECTS = {
    "carton": (0.064, 0.44, "box"),
    "soda-can": (0.066, 0.35, "cylinder"),
    "bottle-ketchup": (0.055, 0.26, "cylinder"),
    "carton-small": (0.055, 0.18, "box"),
    "pear": (0.070, 0.16, "convex"),
    "can": (0.075, 0.32, "cylinder"),
    "peanut-butter": (0.075, 0.31, "cylinder"),
    "orange": (0.068, 0.165, "convex"),
    "chocolate-wrapper": (0.14, 0.09, "box"),
    "apple": (0.072, 0.155, "convex"),
    "tomato": (0.065, 0.12, "convex"),
    "waffle": (0.10, 0.045, "box"),
}


def orient(line: str) -> tuple[float, float, float]:
    x, y, z = map(float, line.split()[1:4])
    return x, -z, y  # Y-up to Z-up, preserving winding


def vector(values):
    return " ".join(f"{v:.9g}" for v in values)


def normalize(source: str, name: str, width: float) -> tuple[str, list[float]]:
    lines = source.splitlines()
    vertices = [orient(line) for line in lines if line.startswith("v ")]
    axes = list(zip(*vertices, strict=True))
    center = [(max(axis) + min(axis)) / 2 for axis in axes]
    spans = [max(axis) - min(axis) for axis in axes]
    scale = width / spans[0]
    obj = ["# Kenney Food Kit 2.0 (CC0)", "mtllib colormap.mtl", f"o {name}"]
    for vertex in vertices:
        obj.append("v " + vector((v - c) * scale for v, c in zip(vertex, center, strict=True)))
    obj.extend(line for line in lines if line.startswith("vt "))
    obj.extend("vn " + vector(orient(line)) for line in lines if line.startswith("vn "))
    obj.append("usemtl colormap")
    # The pinned export repeats each triangle. Preserve distinct UVs and normals.
    obj.extend(dict.fromkeys(line for line in lines if line.startswith("f ")))
    return "\n".join(obj) + "\n", [round(s * scale, 7) for s in spans]


def prepare(archive: Path, dest: Path) -> None:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the pinned Food Kit 2.0 archive. Check the upstream version.")
    meshes = dest / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    entries = []
    with zipfile.ZipFile(archive) as kit:
        notice = kit.read("License.txt").decode().splitlines()
        text = "\n".join(line.rstrip() for line in notice).strip("\n") + "\n"
        (dest / "LICENSE-Kenney.txt").write_text(text, encoding="utf-8", newline="\n")
        (meshes / "colormap.png").write_bytes(kit.read(SOURCE + "Textures/colormap.png"))
        material = "newmtl colormap\nKd 1 1 1\nmap_Kd colormap.png\n"
        (meshes / "colormap.mtl").write_text(material, encoding="ascii", newline="\n")
        for name, (width, mass, collision) in OBJECTS.items():
            filename = f"{name}.obj"
            obj, size = normalize(kit.read(SOURCE + filename).decode(), name, width)
            (meshes / filename).write_text(obj, encoding="ascii", newline="\n")
            entries.append(dict(name=name, size=size, mass=mass, collision=collision))
    catalog = {
        "version": 1,
        "source": {
            "title": "Kenney Food Kit 2.0",
            "url": "https://kenney.nl/assets/food-kit",
            "license": "CC0-1.0",
            "archive_sha256": SHA256,
        },
        "units": {"size": "m", "mass": "kg"},
        "up": "Z",
        "friction": 0.7,
        "objects": entries,
    }
    (dest / "catalog.json").write_text(
        json.dumps(catalog, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    prepare(args.archive, args.out)
