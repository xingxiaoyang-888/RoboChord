"""Run a policy in a public space while protecting the simulator's native contract."""

from copy import deepcopy
from dataclasses import replace

import pytest

from robochord import (
    Action,
    Agent,
    ContractError,
    Observation,
    ReachPolicy,
    Stepwise,
    Tool,
    Transition,
)
from robochord.embodiment import EmbodiedEnv, ReachEmbodiment
from robochord.envs import GymRobot
from robochord.envs.bullet import PandaReach


def _integer_tool(name, low, high):
    schema = {
        "type": "object",
        "properties": {"x": {"type": "integer", "minimum": low, "maximum": high}},
        "required": ["x"],
        "additionalProperties": False,
    }
    return Tool(name, "Position or delta in cm", schema)


class Rail:
    """A carriage moves at most two centimeters per step."""

    task = "Reach 3 cm"
    closes = 0

    def __init__(self):
        self.tools = (_integer_tool("move", -2, 2),)

    def reset(self, *, seed):
        self.state = {"position": 0, "encoder": 42}
        self.commands = []
        return Observation(self.state, b"camera")

    def step(self, action):
        self.commands.append(action)
        self.state["position"] += action.arguments["x"]
        at_goal = self.state["position"] == 3
        return Transition(Observation(self.state, b"frame"), 1.0, success=at_goal)

    def close(self):
        self.closes += 1


class Position:
    def reset(self, *, seed):
        self.seed = seed
        self.feedback = []

    def tools(self, native):
        # An adapter can edit its own copies without changing the simulator's limits.
        native[0].parameters.clear()
        self.schema = (_integer_tool("seek", 0, 8),)
        return self.schema

    def observe(self, native):
        native.state.pop("encoder")
        return native

    def act(self, action, native):
        assert native.state["encoder"] == 42
        self.feedback.append(native.state["position"])
        delta = action.arguments.pop("x") - native.state["position"]
        return Action("move", {"x": min(max(delta, -2), 2)})


def test_local_workflow_preserves_both_actions_across_a_buffered_chunk(tmp_path):
    from robochord import Episode, run_workflow

    class Seek:
        def propose(self, request):
            assert request.turn.tools[0].name == "seek"
            assert request.turn.observation.state == {"position": 0}
            return [Action("seek", {"x": 3})] * request.max_actions

    config = {
        "model": {"provider": "local", "name": "policy"},
        "harness": {"type": "chunked", "chunk": 2},
        "environment": {
            "backend": "local",
            "name": "rail",
            "embodiment": {"type": "local", "name": "carriage"},
        },
        "evaluation": {"seeds": [2, 7]},
    }
    factories = {"rail": Rail, "carriage": Position, "policy": Seek}
    rows = run_workflow(config, factories=factories, output=tmp_path)
    assert len(rows) == 2
    for seed in (2, 7):
        run = Episode.load(tmp_path / f"seed-{seed}.json")
        assert run.model_calls == 1 and run.success
        assert [step.action for step in run.steps] == [Action("seek", {"x": 3})] * 2
        assert [step.native_action for step in run.steps] == [
            Action("move", {"x": 2}),
            Action("move", {"x": 1}),
        ]


def test_public_state_and_native_feedback_are_independent():
    rail, body = Rail(), Position()
    env = EmbodiedEnv(rail, body)
    assert env.task == rail.task
    with pytest.raises(RuntimeError):
        env.step(Action("seek", {"x": 3}))
    initial = env.reset(seed=7)
    assert initial == Observation({"position": 0}, b"camera")
    assert env.last_native_action is None and body.seed == 7
    assert rail.tools[0].parameters and env.tools[0].name == "seek"
    initial.state["position"] = 5
    target = Action("seek", {"x": 3})
    first = env.step(target)
    assert first == Transition(Observation({"position": 2}, b"frame"), 1.0, success=False)
    env.last_native_action.arguments.clear()
    assert env.last_native_action == rail.commands[0] == Action("move", {"x": 2})
    assert env.step(target).success is True
    assert target.arguments == {"x": 3}
    assert body.feedback == [0, 2] and first.observation.state == {"position": 2}
    assert rail.commands[-1] == Action("move", {"x": 1})
    with pytest.raises(RuntimeError):
        env.step(target)
    env.reset(seed=3)
    assert body.feedback == [] and body.seed == 3 and env.last_native_action is None
    env.close()
    env.close()
    assert rail.closes == 1
    with pytest.raises(RuntimeError):
        env.reset(seed=7)
    with pytest.raises(RuntimeError):
        env.step(target)


def test_both_schemas_are_enforced_even_if_user_mutates_tools():
    rail, body = Rail(), Position()
    env = EmbodiedEnv(rail, body)
    env.reset(seed=0)
    env.tools[0].parameters.clear()
    body.schema[0].parameters.clear()
    with pytest.raises(ContractError, match="maximum"):
        env.step(Action("seek", {"x": 9}))
    assert not body.feedback
    body.act = lambda *_: Action("move", {"x": 8})
    with pytest.raises(ContractError, match="maximum"):
        env.step(Action("seek", {"x": 3}))
    assert not rail.commands and env.last_native_action is None


@pytest.mark.parametrize("invalid", ["adapter", "reset", "tools", "observation", "action"])
def test_reject_malformed_mappings(invalid):
    rail, body = Rail(), Position()
    with pytest.raises(ContractError):
        if invalid == "adapter":
            EmbodiedEnv(rail, object())
        if invalid == "reset":
            body.reset = True
        if invalid == "tools":
            body.tools = lambda _: None
        if invalid == "observation":
            body.observe = lambda _: Observation({"x": float("nan")})
        if invalid == "action":
            body.act = lambda *_: [Action("move", {"x": 1})]
        env = EmbodiedEnv(rail, body)
        env.reset(seed=0)
        env.step(Action("seek", {"x": 3}))


@pytest.mark.parametrize("signal", ["truncated", "terminated"])
def test_preserve_terminal_flags_and_unknown_success(signal):
    rail = Rail()
    env = EmbodiedEnv(rail, Position())
    env.reset(seed=0)
    reading = Observation(rail.state)
    result = Transition(reading, -1.2, **{signal: True})
    rail.step = lambda _: result
    assert env.step(Action("seek", {"x": 3})) == replace(
        result, observation=Observation({"position": 0})
    )
    with pytest.raises(RuntimeError):
        env.step(Action("seek", {"x": 3}))


def test_native_validation_runs_before_projecting_or_reusing_state():
    rail = Rail()
    env = EmbodiedEnv(rail, Position())
    env.reset(seed=0)
    rail.step = lambda _: Transition(Observation({"encoder": float("nan")}), 1)
    with pytest.raises(ContractError):
        env.step(Action("seek", {"x": 3}))
    with pytest.raises(RuntimeError):
        env.step(Action("seek", {"x": 3}))


def test_reach_rejects_wrong_task_with_identical_control_schema():
    body = ReachEmbodiment()
    assert body.tools(PandaReach.tools)[0].name == "reach"
    with pytest.raises(ContractError, match="supports"):
        body.observe(Observation({"environment": "FetchPickAndPlace-v4"}))
    with pytest.raises(ContractError, match="gripper_xyz"):
        body.observe(Observation({"environment": "FetchReach-v4", "gripper_xyz": [1, 2]}))
    with pytest.raises(ContractError, match="four-dimensional"):
        body.tools(Rail().tools)


@pytest.mark.parametrize("name", ["FetchReach-v4", "PandaReach-v0"])
def test_shared_reach_view_preserves_jpeg_and_feedback_direction(name):
    body = ReachEmbodiment(gain=0.5)
    state = {
        "environment": name,
        "gripper_xyz": [0, 1, 3],
        "achieved_goal": [0, 1, 3],
        "desired_goal": [1, 1, 2],
        "hidden": [17],
    }
    frame = Observation(deepcopy(state), b"jpeg")
    view = body.observe(frame)
    assert view.image == b"jpeg"
    assert set(view.state) == {"gripper_xyz", "desired_goal", "achieved_goal"}
    view.state["gripper_xyz"].clear()
    assert frame.state == state
    assert body.act(Action("reach", {"xyz": state["desired_goal"]}), frame) == Action(
        "control", {"values": [1.0, 0.0, -1.0, 0.0]}
    )


@pytest.mark.sim
def test_mujoco_stepwise_reach():
    pytest.importorskip("gymnasium_robotics")
    env = EmbodiedEnv(GymRobot("reach"), ReachEmbodiment(gain=0.3))
    with Agent(ReachPolicy(), Stepwise(), env) as agent:
        run = agent.run("Reach the target", seed=2)
    assert run.success and len(run.steps) >= 2
    assert run.steps[0].action == run.steps[1].action
    assert run.steps[0].native_action != run.steps[1].native_action
    assert run.steps[-1].native_action == env.last_native_action
    assert all(s.action.name == "reach" and s.native_action.name == "control" for s in run.steps)
