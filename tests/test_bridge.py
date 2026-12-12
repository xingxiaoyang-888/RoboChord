"""Contract tests with Gymnasium boxes and simulated SDK objects, no renderer required."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robochord import Action, Agent, ContractError, Stepwise
from robochord.envs.bridge import TensorBridge, make_bridge
from robochord.models import ZeroPolicy

gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")


def _env():
    base = Mock(num_envs=1, device="cpu")
    base.single_action_space = gym.spaces.Box(
        low=np.array([-np.inf, -2.0], dtype=np.float32),
        high=np.array([np.inf, 0.1], dtype=np.float32),
    )
    env = Mock(unwrapped=base)
    obs = {"policy": {"joint": np.array([[0.0, 1.0]])}, "critic": [[999]]}
    env.reset.return_value = obs, {"success": True}
    env.step.return_value = [[7]], np.array([1.5]), [False], [True], {}
    env.render.return_value = np.zeros((1, 4, 4, 4), dtype=np.uint8)
    return env


@pytest.fixture
def tensor(monkeypatch):
    def as_tensor(data, *, dtype, device):
        assert device == "cpu" and dtype == np.float32
        return np.array(data, dtype=dtype)

    stub = Mock(side_effect=as_tensor)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=stub, float32=np.float32))
    return stub


def test_torch_contract_and_terminal_transition(tensor):
    env = _env()
    bridge = TensorBridge(env, "sim", rgb=True)
    action = Action("control", {"values": [1, -2]})
    with pytest.raises(RuntimeError, match="Reset"):
        bridge.step(action)
    first = bridge.reset(seed=15)
    env.reset.assert_called_once_with(seed=15)
    assert first.state == {"environment": "sim", "observation": {"joint": [0.0, 1.0]}}
    assert first.image.startswith(b"\xff\xd8")
    env.reset.return_value[0]["policy"]["joint"][0, 0] = 5.0
    assert first.state["observation"]["joint"][0] == 0
    for values in [[1.1, 0], [0, 0.11], [0, True], [0], [0, float("nan")]]:
        with pytest.raises(ContractError):
            bridge.step(Action("control", {"values": values}))
    tensor.assert_not_called()
    env.step.assert_not_called()
    result = bridge.step(action)
    np.testing.assert_array_equal(env.step.call_args.args[0], [[1.0, -2.0]])
    assert result.reward == 1.5 and result.truncated and not result.terminated
    assert result.success is None and result.observation.state["observation"] == [7]
    with pytest.raises(RuntimeError, match="Reset"):
        bridge.step(action)
    bridge.close()
    bridge.close()
    env.close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        bridge.reset(seed=0)


@pytest.mark.parametrize("rgb", [False, True])
def test_maniskill_factory_and_success(monkeypatch, tensor, rgb):
    mod = SimpleNamespace(envs=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mani_skill", mod)
    monkeypatch.setitem(sys.modules, "mani_skill.envs", mod.envs)
    env = _env()
    env.step.return_value = [[1]], [0.0], [True], False, {"success": np.array([True])}
    make = Mock(return_value=env)
    monkeypatch.setattr(gym, "make", make)
    bridge = make_bridge("maniskill", "PickCube-v1", rgb=rgb)
    make.assert_called_once_with(
        "PickCube-v1",
        num_envs=1,
        obs_mode="state",
        sim_backend="cpu",
        render_backend="gpu" if rgb else "none",
        render_mode="rgb_array" if rgb else None,
    )
    with Agent(ZeroPolicy(), Stepwise(), bridge) as agent:
        ep = agent.run(bridge.task, seed=7)
    assert ep.success and len(ep.steps) == 1
    assert (ep.initial.image is not None) == rgb
    assert env.render.call_count == (2 if rgb else 0)
    env.close.assert_called_once()


@pytest.fixture
def isaac(monkeypatch):
    events = []
    app = Mock()
    app.is_running.return_value = True
    app.close.side_effect = lambda: events.append("app.close")
    launcher = Mock(return_value=SimpleNamespace(app=app))
    lab = SimpleNamespace(app=SimpleNamespace(AppLauncher=launcher))
    tasks = SimpleNamespace(utils=SimpleNamespace(parse_env_cfg=Mock(return_value="cfg")))
    monkeypatch.setitem(sys.modules, "isaaclab", lab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", lab.app)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks", tasks)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks.utils", tasks.utils)
    env = _env()
    env.close.side_effect = lambda: events.append("env.close")
    make = Mock(return_value=env)
    monkeypatch.setattr(gym, "make", make)
    return app, launcher, events, make, tasks.utils.parse_env_cfg


@pytest.mark.parametrize("external", [False, True])
def test_isaac_app_ownership_and_autoreset(isaac, tensor, external):
    app, launch, events, make, parse = isaac
    bridge = make_bridge("isaaclab", "Isaac-Reach-Franka-v0", app=app if external else None)
    if external:
        launch.assert_not_called()
    else:
        launch.assert_called_once_with(headless=True, enable_cameras=False, device="cpu")
    parse.assert_called_once_with("Isaac-Reach-Franka-v0", device="cpu", num_envs=1)
    make.assert_called_once_with("Isaac-Reach-Franka-v0", cfg="cfg", render_mode=None)
    with Agent(ZeroPolicy(), Stepwise(), bridge) as agent:
        ep = agent.run(bridge.task)
    assert ep.steps[-1].observation.state["autoreset"] is True
    assert ep.success is None and ep.stop == "truncated"
    assert events == (["env.close"] if external else ["env.close", "app.close"])


def test_invalid_environment_still_closes_isaac(isaac):
    _, _, events, make, _ = isaac
    make.return_value.unwrapped.num_envs = 3
    with pytest.raises(ValueError, match="num_envs"):
        make_bridge("isaaclab", "Isaac-Reach-Franka-v0")
    assert events == ["env.close", "app.close"]


def test_stopped_isaac_app(isaac):
    app, _, events, make, _ = isaac
    app.is_running.return_value = False
    with pytest.raises(RuntimeError, match="no longer running"):
        make_bridge("isaaclab", "Isaac-Reach-Franka-v0")
    make.assert_not_called()
    assert events == ["app.close"]


@pytest.mark.parametrize(
    "transition",
    [
        ([[0], [1]], [0.0], [False], [False], {}),
        ([[0]], [float("inf")], False, False, {}),
        ([[0]], [1, 2], False, False, {}),
        ([[0]], [0], [2], False, {}),
        ([[0]], [0], False, True, {"success": [[1, 0]]}),
    ],
)
def test_bad_transition_requires_reset(transition, tensor):
    env = _env()
    env.step.return_value = transition
    bridge = TensorBridge(env, "sim")
    bridge.reset(seed=4)
    action = Action("control", {"values": [0, 0]})
    with pytest.raises(ContractError):
        bridge.step(action)
    with pytest.raises(RuntimeError, match="Reset"):
        bridge.step(action)
    env.step.assert_called_once()
    bridge.close()


def test_invalid_factory_inputs():
    with pytest.raises(ValueError, match="registered task"):
        make_bridge("maniskill", "module:PickCube-v1")
    with pytest.raises(ValueError, match="device"):
        make_bridge("isaaclab", "Isaac-Reach-Franka-v0", device="gpu0")
    with pytest.raises(ValueError, match="maniskill or isaaclab"):
        make_bridge("other", "PickCube-v1")


def test_maniskill_scene_requires_device(monkeypatch):
    package = SimpleNamespace(envs=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mani_skill", package)
    monkeypatch.setitem(sys.modules, "mani_skill.envs", package.envs)
    monkeypatch.setattr(
        gym, "make", Mock(side_effect=RuntimeError("failed to find a rendering device"))
    )
    with pytest.raises(ValueError, match="Vulkan"):
        make_bridge("maniskill", "PickCube-v1")
