"""Drop each catalog object on a floor using its native simulator format."""

import math

import pytest

from robochord.assets import export_assets, list_objects

pytestmark = pytest.mark.sim
objects = pytest.mark.parametrize("obj", list_objects(), ids=lambda obj: obj.name)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("export") / "objects and scenes"
    export_assets(path)
    return path


@objects
def test_mujoco_drop(obj, bundle):
    mj = pytest.importorskip("mujoco")
    xml = bundle / "objects" / obj.name / f"{obj.name}.xml"
    for model in (mj.MjModel.from_xml_string(obj.mjcf), mj.MjModel.from_xml_path(str(xml))):
        assert model.nq == 7
        assert model.body("object").mass[0] == pytest.approx(obj.mass)
        data = mj.MjData(model)
        # Start above contact range, even if the exported pose is already near the floor.
        start = obj.size[2] / 2 + 0.03
        data.qpos[2] = start
        mj.mj_step(model, data, nstep=round(2 / model.opt.timestep))
        assert all(map(math.isfinite, data.qpos))
        assert 0 < data.qpos[2] < start
        assert abs(data.qvel[2]) < 0.02
        assert data.ncon and min(c.dist for c in data.contact) > -0.003


def test_mujoco_groceries(bundle):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_path(str(bundle / "scenes" / "groceries.xml"))
    assert model.nq == 7 * len(list_objects())
    data = mj.MjData(model)
    mj.mj_step(model, data, nstep=round(1 / model.opt.timestep))
    assert all(map(math.isfinite, data.qpos))
    assert all(z > 0 for z in data.qpos[2::7])


@objects
def test_bullet_drop(obj, bundle):
    pb = pytest.importorskip("pybullet")
    client = pb.connect(pb.DIRECT)
    assert client >= 0
    try:
        pb.setGravity(0, 0, -9.81, physicsClientId=client)
        plane = pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=client)
        floor = pb.createMultiBody(baseCollisionShapeIndex=plane, physicsClientId=client)
        urdf = bundle / "objects" / obj.name / f"{obj.name}.urdf"
        start = obj.size[2] / 2 + 0.03
        body = pb.loadURDF(
            str(urdf), [0, 0, start], flags=pb.URDF_USE_INERTIA_FROM_FILE, physicsClientId=client
        )
        assert pb.getDynamicsInfo(body, -1, physicsClientId=client)[0] == pytest.approx(obj.mass)
        for _ in range(480):
            pb.stepSimulation(physicsClientId=client)
        position, _ = pb.getBasePositionAndOrientation(body, physicsClientId=client)
        velocity, _ = pb.getBaseVelocity(body, physicsClientId=client)
        assert all(map(math.isfinite, position))
        assert 0 < position[2] < start
        assert abs(velocity[2]) < 0.02
        contacts = pb.getContactPoints(body, floor, physicsClientId=client)
        # Bullet reports signed contact distance in meters at index 8.
        assert contacts and min(c[8] for c in contacts) > -0.003
    finally:
        pb.disconnect(physicsClientId=client)
