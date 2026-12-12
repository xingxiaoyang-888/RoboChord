"""The full library can be browsed without a simulator and moved after export."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from robochord.assets.library import export_library, library
from robochord.assets.scenes import scene_spec


def test_library_index():
    index = library()
    assert index == json.loads(json.dumps(index, allow_nan=False))
    assert {key: len(entries) for key, entries in index.items()} == {
        "objects": 16,
        "robots": 6,
        "stages": 4,
        "fixtures": 4,
        "tasks": 6,
        "materials": 6,
        "templates": 9,
    }
    assert all(entry["mass"] > 0 and min(entry["size"]) > 0 for entry in index["objects"].values())
    assert index["robots"]["gantry"]["bundled"]
    assert not index["robots"]["panda"]["bundled"]
    assert index["robots"]["shadow-hand"]["tabletop"]
    assert not index["robots"]["fetch"]["tabletop"]
    assert set(index["materials"]["wood"]) == {"friction", "time_constant", "damping_ratio"}
    assert {spec["task"] for spec in index["templates"].values()} == set(index["tasks"])
    index["stages"].clear()
    assert "kitchen" in library()["stages"]


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("library")
    return export_library(root / "original").rename(root / "another location")


def test_export_layout_and_references(pack):
    index = json.loads((pack / "library.json").read_text(encoding="utf-8"))
    assert index == library()
    for file in ("LICENSE", "LICENSE-Kenney.txt", "catalog.json", "README.md", "LIBRARY.md"):
        assert (pack / file).is_file()
    assert len(list(pack.rglob("*.urdf"))) == 12
    scenes = {p.stem for p in (pack / "scenes").glob("*.xml")}
    assert scenes == {
        "groceries",
        "gantry",
        *index["templates"],
        *(f"stage-{s}" for s in index["stages"]),
    }
    for name in index["templates"]:
        exported = yaml.safe_load(
            (pack / "templates" / f"{name}.yaml").read_text(encoding="utf-8")
        )
        assert exported == scene_spec(name)
    for path in (pack / "scenes").glob("*.xml"):
        for node in ET.parse(path).iter():
            if "file" in node.attrib:
                ref = Path(node.attrib["file"])
                assert not ref.is_absolute()
                assert (path.parent / ref).resolve(strict=True).is_relative_to(pack.resolve())


def test_export_preserves_existing_files(tmp_path):
    path = tmp_path / "library.json"
    path.write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_library(tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text(encoding="utf-8") == "mine"


@pytest.mark.sim
def test_reload_after_move(pack):
    mj = pytest.importorskip("mujoco")
    for path in (pack / "scenes").glob("*.xml"):
        model = mj.MjModel.from_xml_path(str(path))
        data = mj.MjData(model)
        gantry = "gantry_z" in {model.actuator(i).name for i in range(model.nu)}
        if gantry:
            mj.mj_resetDataKeyframe(model, data, model.key("home").id)
            assert data.qpos == pytest.approx(model.qpos0)
            assert data.ctrl == pytest.approx([0, 0, 0.235, 0.055, 0.055])
        mj.mj_step(model, data, nstep=200)
        if gantry:
            assert data.joint("gantry_z").qpos[0] == pytest.approx(0.235, abs=0.001)
