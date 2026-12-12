"""Exercise catalog and portable exports without optional physics engines."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from robochord.assets import export_assets, get_object, list_objects


def test_catalog_matches_geometry(tmp_path):
    bundle = export_assets(tmp_path / "bundle")
    catalog = json.loads((bundle / "catalog.json").read_text(encoding="utf-8"))
    assert catalog["source"]["license"] == "CC0-1.0"
    assert "Kenney" in (bundle / "LICENSE-Kenney.txt").read_text(encoding="utf-8")
    assert len(catalog["objects"]) == len(list_objects()) == 12
    for obj in list_objects():
        assert get_object(obj.name) == obj
        assert obj.mass > 0 and obj.collision in {"convex", "box", "cylinder"}
        lines = (bundle / "meshes" / f"{obj.name}.obj").read_text(encoding="ascii").splitlines()
        vertices = [list(map(float, row.split()[1:])) for row in lines if row.startswith("v ")]
        for axis, span in zip(zip(*vertices, strict=True), obj.size, strict=True):
            assert span > 0
            assert max(axis) == pytest.approx(span / 2, abs=1e-7)
            assert min(axis) == pytest.approx(-span / 2, abs=1e-7)


def test_portable_export(tmp_path):
    root = export_assets(tmp_path / "a").rename(tmp_path / "b")
    files = list(root.rglob("*.xml")) + list(root.rglob("*.urdf"))
    assert len(files) == 2 * len(list_objects()) + 1
    for path in files:
        model = ET.parse(path)
        for node in model.iter():
            for key in ("file", "filename"):
                if key in node.attrib:
                    ref = Path(node.attrib[key])
                    assert not ref.is_absolute()
                    resolved = (path.parent / ref).resolve(strict=True)
                    assert resolved.is_relative_to(root.resolve())
        if path.suffix == ".urdf":
            obj = get_object(path.stem)
            assert float(model.find("link/inertial/mass").attrib["value"]) == obj.mass
            shape = "mesh" if obj.collision == "convex" else obj.collision
            assert model.find(f"link/collision/geometry/{shape}") is not None


def test_place_multiple_objects():
    scene = ET.fromstring("<mujoco><worldbody><body name='arm'/></worldbody></mujoco>")
    apple = get_object("apple")
    for i in range(2):
        apple.add_to(scene, name=f"fruit-{i}", position=(0.1 * i, 0, 0.04))
    get_object("can").add_to(scene, name="tin", position=(0, 0.1, 0.05))
    assert len(scene.findall("worldbody/body")) == 4
    assert len(scene.findall("asset/texture")) == 1
    assert len(scene.findall("asset/mesh")) == 2
    assert scene.find("worldbody/body[@name='tin']").get("pos") == "0 0.1 0.05"
    with pytest.raises(ValueError, match="unique"):
        apple.add_to(scene, name="arm", position=(0, 0, 0))
    with pytest.raises(ValueError, match="finite"):
        apple.add_to(scene, name="other", position=(0, 0, float("nan")))
    with pytest.raises(KeyError, match="Unknown object"):
        get_object("../apple")
