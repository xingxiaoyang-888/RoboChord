"""Every room uses the same tabletop and camera frame."""

import xml.etree.ElementTree as ET

import pytest

from robochord.assets import get_object
from robochord.assets.stages import STAGES, add_stage


def test_invalid_and_repeated_stage():
    root = ET.Element("mujoco")
    with pytest.raises(ValueError, match="Unknown stage"):
        add_stage(root, "missing")
    assert not len(root)
    add_stage(root, "office")
    with pytest.raises(ValueError, match="table"):
        add_stage(root, "workbench")


@pytest.mark.parametrize("name", STAGES)
def test_room_layout(name):
    root = ET.fromstring("<mujoco><compiler angle='radian'/><asset/><worldbody/></mujoco>")
    add_stage(root, name)
    assert {cam.get("name") for cam in root.iter("camera")} == {"overview", "top"}
    solids = {g.get("name") for g in root.iter("geom") if g.get("contype") != "0"}
    assert solids == {"table", "stage_floor"}
    # Decorative shapes must leave the shared tabletop workspace clear.
    for geom in root.iter("geom"):
        if geom.get("contype") == "0":
            x, y, z = map(float, geom.attrib["pos"].split())
            extent = [float(n) for n in geom.attrib["size"].split()]
            assert z + extent[-1] <= 0 or abs(x) - extent[0] > 0.55 or abs(y) - extent[-2] > 0.36


@pytest.mark.sim
@pytest.mark.parametrize("name", STAGES)
def test_drop_at_table_edge(name):
    mj = pytest.importorskip("mujoco")
    root = ET.Element("mujoco")
    add_stage(root, name)
    obj = get_object("carton")
    obj.add_to(root, name="item", position=(0.55, -0.36, 0.12))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert list(model.geom("table").size) == pytest.approx([0.6, 0.4, 0.025])
    assert model.geom("stage_floor").pos[2] == pytest.approx(-0.76)
    data = mj.MjData(model)
    mj.mj_step(model, data, nstep=500)
    assert data.body("item").xpos[2] == pytest.approx(obj.size[2] / 2, abs=0.001)
    assert any(model.geom("table").id in contact.geom for contact in data.contact)
