import json
import math
from unittest.mock import Mock

import pytest

from robochord import Action, Agent, Chunked, ContractError, Stepwise, build_agent
from robochord.envs import GymRobot
from robochord.models import DemoPolicy, ZeroPolicy

pytest.importorskip("gymnasium_robotics")
gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")
pytestmark = pytest.mark.sim


@pytest.mark.parametrize("preset", ["reach", "pick"])
@pytest.mark.parametrize("harness", [Stepwise(), Chunked(4)])
def test_fetch(preset, harness):
    env = GymRobot(preset)
    with Agent(DemoPolicy(), harness, env) as agent:
        run = agent.run(env.task, seed=2)
    assert run.success and run.stop == "success"
    assert run.initial.image is None
    assert all(len(s.action.arguments["values"]) == 4 for s in run.steps)
    if preset == "pick":
        assert (
            max(s.observation.state["block_xyz"][2] for s in run.steps)
            > run.initial.state["block_xyz"][2] + 0.05
        )


@pytest.mark.parametrize(
    "task,provider,width", [("hand", "demo", 20), ("pick", "demo", 4), ("humanoid", "zero", 17)]
)
def test_system210_native_controls(task, provider, width):
    # The 25 Hz schedule is a logical clock for Humanoid-v5.
    config = {
        "environment": {"backend": "mujoco", "task": task},
        "model": {"provider": provider},
        "harness": {
            "type": "system210",
            "system2": {"model": {"provider": "demo"}, "frequency": 10},
            "system1": {"frequency": 25},
            "system0": {"controller": "native", "frequency": 25},
        },
    }
    with build_agent(config) as agent:
        run = agent.run(agent.env.task, seed=7, max_steps=4)
    assert len(run.steps) == 4
    assert [d.roles for d in run.decisions] == [
        ("system2", "system1"),
        ("system1",),
        ("system1",),
        ("system2", "system1"),
    ]
    for decision, step in zip(run.decisions, run.steps, strict=True):
        assert decision.system.fresh and decision.system.target == step.action
        assert len(step.action.arguments["values"]) == width


def test_shadow_hand():
    from robochord.models.hand import HandReachPolicy

    env = GymRobot("hand")
    with Agent(HandReachPolicy(), Stepwise(), env) as agent:
        ep = agent.run(env.task, seed=7)
    assert ep.success and len(ep.steps) > 1
    assert len(ep.steps[0].action.arguments["values"]) == 20


def test_humanoid_preserves_unknown_success():
    env = GymRobot("humanoid")
    with Agent(ZeroPolicy(), Chunked(4), env) as agent:
        run = agent.run(env.task, seed=1, max_steps=5)
    assert run.success is None and len(run.steps) == 5 and math.isfinite(run.total_reward)
    assert len(run.steps[0].action.arguments["values"]) == 17


@pytest.mark.parametrize("values", [[0, 0, 0], [2, 0, 0, 0], [0, 0, 0, float("inf")]])
def test_bad_controls_rejected(values):
    class OutOfRange:
        def propose(self, request):
            return [Action("control", {"values": values})]

    with Agent(OutOfRange(), Stepwise(), GymRobot("reach")) as agent, pytest.raises(ContractError):
        agent.run("Move")


def test_reject_non_box_env():
    with pytest.raises(ValueError, match="Box"):
        GymRobot("CartPole-v1")


def test_camera_preserves_fetch_trajectory(monkeypatch):
    """Run real physics twice. Replace just the OpenGL output for headless CI."""
    with Agent(DemoPolicy(), Chunked(4), GymRobot("pick")) as agent:
        reference = agent.run(agent.env.task, seed=7)

    camera = GymRobot("pick", rgb=True)
    base = camera._env.unwrapped
    target = base.model.site("target0").id
    frames = []

    def pixels(mode):
        assert mode == "rgb_array"
        frames.append(base.data.site_xpos[target].copy())
        return np.zeros((12, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(base.mujoco_renderer, "render", pixels)
    with Agent(DemoPolicy(), Chunked(4), camera) as agent:
        rendered = agent.run(camera.task, seed=7)

    assert rendered.stop == reference.stop == "success"
    assert len(frames) == 1 + len(reference.steps)
    assert rendered.initial.state == reference.initial.state
    for pos in frames:
        np.testing.assert_allclose(pos, reference.initial.state["desired_goal"])
    for a, b in zip(rendered.steps, reference.steps, strict=True):
        assert a.observation.image.startswith(b"\xff\xd8")
        assert a.observation.state == b.observation.state
        assert a.reward == b.reward and a.action == b.action


def test_hand_camera_restores_markers_on_failure(monkeypatch):
    hand = GymRobot("hand", rgb=True)
    base = hand._env.unwrapped
    raw, _ = hand._env.reset(seed=7)
    original = base.data.site_xpos.copy()

    def fail(mode):
        for prefix, key in [("finger", "achieved_goal"), ("target", "desired_goal")]:
            for i, xyz in enumerate(raw[key].reshape(5, 3)):
                np.testing.assert_allclose(
                    base.data.site_xpos[base.model.site(f"{prefix}{i}").id], xyz
                )
        raise RuntimeError("no GL context")

    monkeypatch.setattr(base.mujoco_renderer, "render", fail)
    try:
        with pytest.raises(ValueError, match="without --rgb") as error:
            hand.reset(seed=7)
        assert isinstance(error.value.__cause__, RuntimeError)
        np.testing.assert_array_equal(base.data.site_xpos, original)
    finally:
        hand.close()


def test_invalid_box_closes_new_environment(monkeypatch):
    backend = Mock(action_space=gym.spaces.Box(-1, 1, shape=(0,), dtype=np.float32))
    monkeypatch.setattr(gym, "make", lambda *a, **kw: backend)
    with pytest.raises(ValueError, match="non-empty"):
        GymRobot("Empty-v0")
    backend.close.assert_called_once_with()


@pytest.fixture
def custom(monkeypatch):
    # Deliberately asymmetric bounds and mixed NumPy/Python observation buffers.
    space = gym.spaces.Box(
        low=np.array([-1.0, 0.0], dtype=np.float32), high=np.array([1.0, 2.0], dtype=np.float32)
    )
    backend = Mock(action_space=space)
    payload = {"sensors": (np.int32(7), [np.array([0.75])])}
    backend.reset.return_value = (payload, {})
    backend.step.return_value = (payload, np.float32(0.5), False, False, {"is_success": None})
    monkeypatch.setattr(gym, "make", lambda *a, **kw: backend)
    env = GymRobot("Custom-v1")
    try:
        yield env, backend
    finally:
        env.close()


def test_native_controls_preserve_limits_and_copy_observations(custom):
    env, backend = custom
    before = env.reset(seed=5)
    backend.reset.return_value[0]["sensors"][1][0][0] = 0.25
    transition = env.step(Action("control", {"values": [-1.0, 2.0]}))
    assert before.state["sensors"] == [7, [[0.75]]]
    assert transition.observation.state["sensors"] == [7, [[0.25]]]
    assert json.loads(json.dumps(before.state)) == before.state
    assert transition.success is None
    actual = backend.step.call_args.args[0]
    np.testing.assert_array_equal(actual, [-1.0, 2.0])
    assert actual.dtype == np.float32
    env.close()
    env.close()
    backend.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="closed"):
        env.reset(seed=5)


@pytest.mark.parametrize(
    "action",
    [
        Action("typo", {"values": [0, 0]}),
        Action("control", {"values": [0, -0.01]}),
        Action("control", {"values": [0, math.nan]}),
        Action("control", {"values": [0, 2.000000001]}),
        Action("control", {"values": [True, 1]}),
    ],
)
def test_direct_steps_reject_invalid_input_before_casting(custom, action):
    env, backend = custom
    env.reset(seed=0)
    with pytest.raises(ContractError):
        env.step(action)
    backend.step.assert_not_called()


@pytest.mark.parametrize("state", [{1: 0}, {"vector": [np.float64(float("inf"))]}])
def test_reject_malformed_observation(custom, state):
    env, backend = custom
    backend.reset.return_value = (state, {})
    with pytest.raises(ContractError):
        env.reset(seed=0)
