"""Native MuJoCo assets remain optional and resolve only from local sources."""

import math
import os
import xml.etree.ElementTree as ET

import pytest

from robochord.assets.robots import ROBOTS, TABLETOP_ROBOTS, add_robot, load_robot, reset_robot
from robochord.assets.scenes import scene_xml


def test_robot_catalog_and_missing_sources(monkeypatch):
    assert set(ROBOTS) == {*TABLETOP_ROBOTS, "fetch", "humanoid"}
    with pytest.raises(KeyError, match="Unknown robot"):
        load_robot("missing")
    root = ET.fromstring('<mujoco><compiler angle="radian"/></mujoco>')
    with pytest.raises(ValueError, match="tabletop robot"):
        add_robot(root, "humanoid")
    monkeypatch.delenv("ROBOCHORD_MENAGERIE", raising=False)
    with pytest.raises(FileNotFoundError, match="ROBOCHORD_MENAGERIE"):
        add_robot(root, "ur5e")
    assert root.find("worldbody") is None


def _engine(name):
    mj = pytest.importorskip("mujoco")
    if name == "ur5e":
        if not os.environ.get("ROBOCHORD_MENAGERIE"):
            pytest.skip("UR5e requires a local MuJoCo Menagerie checkout")
    else:
        pytest.importorskip("gymnasium" if name == "humanoid" else "gymnasium_robotics")
    return mj


@pytest.mark.sim
@pytest.mark.parametrize(
    ("name", "nu"),
    [("panda", 9), ("shadow-hand", 20), ("ur5e", 6), ("fetch", 2), ("humanoid", 17)],
)
def test_native_robot(name, nu):
    mj = _engine(name)
    model = load_robot(name)
    data = mj.MjData(model)
    reset_robot(model, data, name)
    assert model.nu == nu
    mj.mj_step(model, data, nstep=50)
    assert all(map(math.isfinite, data.qpos))
    assert data.time == pytest.approx(model.opt.timestep * 50)


@pytest.mark.sim
@pytest.mark.parametrize("name", TABLETOP_ROBOTS)
def test_robot_and_object_in_one_workbench(name):
    mj = _engine(name)
    xml = scene_xml(
        {
            "stage": "workbench",
            "robot": name,
            "objects": [{"name": "fruit", "asset": "apple", "xy": [0.15, 0.12]}],
        }
    )
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    reset_robot(model, data, name)
    assert not data.ncon
    assert model.actuator_ctrllimited.all()
    for (low, high), ctrl in zip(model.actuator_ctrlrange, data.ctrl, strict=True):
        assert low < high and low <= ctrl <= high
    # A new actuator target must move a robot joint, without resetting the object.
    home = data.qpos.copy()
    data.ctrl[0] += 0.08
    mj.mj_step(model, data, nstep=300)
    assert data.ncon > 0
    assert all(map(math.isfinite, data.qpos))
    assert abs(data.qpos[7] - home[7]) > 0.005
    position = data.body("fruit").xpos.copy()
    assert position[:2] == pytest.approx([0.15, 0.12], abs=0.001)
    reset_robot(model, data, name)
    assert data.qpos[7:] == pytest.approx(home[7:])
    assert data.body("fruit").xpos == pytest.approx(position, abs=1e-5)
