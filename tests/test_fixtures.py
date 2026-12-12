"""Check full-travel motion and independent controls for articulated assets."""

import math
import xml.etree.ElementTree as ET

import pytest

from robochord.assets.fixtures import FIXTURES, add_fixture


def _scene():
    return ET.fromstring("""
        <mujoco>
          <compiler angle="radian"/>
          <worldbody><geom type="plane" size="0 0 .05"/></worldbody>
        </mujoco>
    """)


def test_fixture_placement():
    scene = _scene()
    base = add_fixture(scene, "drawer", name="desk", position=(0.1, 0.2, 0), yaw=math.pi / 2)
    assert base.get("name") == "desk"
    assert base.find("body/site[@name='desk_handle']") is not None
    with pytest.raises(ValueError, match="unique"):
        add_fixture(scene, "switch", name="desk", position=(0, 0, 0))
    with pytest.raises(ValueError, match="finite"):
        add_fixture(scene, "switch", name="bad", position=(0, 0, 0), yaw=math.nan)
    with pytest.raises(KeyError, match="Unknown fixture"):
        add_fixture(scene, "unknown", name="bad", position=(0, 0, 0))
    assert len(scene.findall("worldbody/body")) == 1
    scene.find("compiler").set("angle", "degree")
    with pytest.raises(ValueError, match="radian"):
        add_fixture(scene, "switch", name="another", position=(0, 0, 0))


@pytest.mark.sim
@pytest.mark.parametrize("kind", FIXTURES)
def test_drive_to_both_limits(kind):
    mj = pytest.importorskip("mujoco")
    scene = _scene()
    add_fixture(scene, kind, name="part", position=(0, 0, 0))
    model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    data = mj.MjData(model)
    assert model.nq == model.nu == 1
    limits = model.joint("part_joint").range
    assert limits[0] == 0 < limits[1]
    assert model.actuator("part_drive").ctrlrange == pytest.approx(limits)
    mj.mj_forward(model, data)
    home = data.site("part_handle").xpos.copy()
    for index in (1, 0):
        data.ctrl[0] = limits[index]
        for _ in range(round(1.5 / model.opt.timestep)):
            mj.mj_step(model, data)
            assert data.ncon == 0
            assert -1e-4 <= data.qpos[0] <= limits[1] + 1e-4
        assert data.qpos[0] == pytest.approx(limits[index], abs=1e-4)
        assert abs(data.qvel[0]) < 0.001
        distance = math.dist(home, data.site("part_handle").xpos)
        if index == 1:
            assert distance > 0.01
        else:
            assert distance < 0.0001


@pytest.mark.sim
def test_rotated_drawer_carries_a_free_block():
    mj = pytest.importorskip("mujoco")
    scene = _scene()
    add_fixture(scene, "drawer", name="left", position=(0, 0, 0), yaw=math.pi / 2)
    add_fixture(scene, "drawer", name="right", position=(0.5, 0, 0))
    scene.find("worldbody").append(
        ET.fromstring("""
        <body name="block" pos="0 0 .04">
          <freejoint/>
          <geom type="box" size=".015 .015 .015"/>
        </body>
    """)
    )
    model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_step(model, data, nstep=200)
    distance = model.actuator("left_drive").ctrlrange[1]
    data.actuator("left_drive").ctrl[0] = distance
    mj.mj_step(model, data, nstep=750)
    x, y, z = data.body("block").xpos
    assert x == pytest.approx(distance, abs=0.05)
    assert y == pytest.approx(0, abs=0.001)
    assert z == pytest.approx(0.036, abs=0.001)
    assert data.joint("right_joint").qpos[0] == 0
