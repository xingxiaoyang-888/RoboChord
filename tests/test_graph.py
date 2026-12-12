"""Custom graph nodes share a budget while retaining control of routing and memory."""

from dataclasses import replace

import pytest

from robochord import Action, Agent, ContractError, Episode, Request, Turn
from robochord.envs import Tabletop
from robochord.graph import GraphContext, GraphHarness, ModelRouter, validate_name


def _turn(remaining=2):
    env = Tabletop()
    return Turn(env.task, env.reset(seed=7), env.tools, (), remaining)


PICK = Action("pick", {"block": "coral"})
PLACE = Action("place", {"bin": "coral"})


def test_router_preserves_mixed_replies_and_keeps_aliases_and_model_labels(tmp_path):
    calls = []

    class Planner:
        label = "priority"

        def propose(self, request):
            calls.append(request)
            # An adapter should never corrupt shared node inputs or another request.
            request.turn.observation.state.clear()
            return "coral"

        def __repr__(self):
            raise AssertionError("Never stringify a client")

    class Policy:
        def propose(self, request):
            calls.append(request)
            assert request.turn.task in request.turn.observation.state["blocks"]
            return [PICK, PLACE]

    def plan(ctx: GraphContext):
        ctx.memory["opaque"] = object()
        req = Request(ctx.turn, instruction="Pick a color", role="original")
        ctx.scratch["color"] = ctx.ask("brain.v1", req)
        assert req.role == "original" and "blocks" in req.turn.observation.state
        return "execute"

    def execute(ctx: GraphContext):
        subtask = replace(ctx.turn, task=ctx.scratch["color"])
        return ctx.ask("arm-left", Request(subtask, max_actions=2))

    members = {"brain.v1": Planner(), "arm-left": Policy()}
    router = ModelRouter(members)
    nodes = {"plan": plan, "execute": execute}
    graph = GraphHarness(nodes, start="plan", max_hops=2)
    members.clear()
    nodes.clear()
    assert router.names == ("brain.v1", "arm-left")
    with Agent(router, graph, Tabletop()) as agent:
        run = agent.run(Tabletop.task, max_steps=2, max_calls=2)
    assert "brain.v1=priority" in run.model and "arm-left=Policy" in run.model
    assert [r.role for r in calls] == ["brain.v1", "arm-left"]
    assert calls[0].instruction == "Pick a color" and calls[1].max_actions == 2
    assert graph.last_path == ("plan", "execute")
    assert run.model_calls == 2 and len(run.decisions) == 1
    assert [step.action for step in run.steps] == [PICK, PLACE]
    # Trace the routing without serializing opaque user memory or native replies.
    path = tmp_path / "run.json"
    run.save(path)
    (saved,) = Episode.load(path).decisions
    assert saved.path == graph.last_path
    assert saved.calls == ("brain.v1", "arm-left")


def test_rule_only_memory_lives_for_one_episode_and_scratch_for_one_decision():
    contexts = []

    def route(ctx):
        assert not ctx.scratch
        contexts.append(ctx)
        if ctx.turn.observation.state["held"]:
            return "release"
        assert not ctx.memory
        ctx.scratch["visits"] = 0
        return "choose"

    def choose(ctx):
        ctx.scratch["visits"] += 1
        if ctx.scratch["visits"] == 1:
            return "choose"
        ctx.memory["picked"] = "coral"
        return (PICK,)

    def release(ctx):
        return [Action("place", {"bin": ctx.memory["picked"]})]

    graph = GraphHarness(
        {"route": route, "choose": choose, "release": release}, start="route", max_hops=3
    )
    with Agent(ModelRouter({}), graph, Tabletop()) as agent:
        for _ in range(2):
            run = agent.run(Tabletop.task, max_steps=2, max_calls=0)
            assert run.model_calls == 0
            assert run.steps[-1].observation.state["sorted"] == ["coral"]
            assert run.decisions[0].path == ("route", "choose", "choose")
            assert graph.last_path == ("route", "release")
    assert contexts[0].memory is contexts[1].memory
    assert contexts[1].memory is not contexts[2].memory
    assert contexts[0].scratch == {"visits": 2}
    assert contexts[1].scratch == {}


def test_cycle_without_model_calls_is_bounded_and_never_steps():
    graph = GraphHarness({"A": lambda c: "B", "B": lambda c: "A"}, start="A", max_hops=3)
    with Agent(ModelRouter({}), graph, Tabletop()) as agent:
        with pytest.raises(ContractError, match="max_hops"):
            agent.run(Tabletop.task, max_calls=0)
        assert not agent.last_episode.steps
        assert agent.last_episode.stop == "error"
    assert graph.last_path == ("A", "B", "A")


def test_model_budget_interrupts_a_retry_before_the_next_adapter_call():
    class Retry:
        def __init__(self):
            self.calls = 0

        def propose(self, request):
            self.calls += 1
            return "retry"

    adapter = Retry()
    graph = GraphHarness({"retry": lambda c: c.ask("actor", Request(c.turn))}, start="retry")
    with Agent(ModelRouter({"actor": adapter}), graph, Tabletop()) as agent:
        run = agent.run(Tabletop.task, max_calls=2)
    assert run.stop == "call_budget" and not run.steps
    assert run.model_calls == adapter.calls == 2
    assert graph.last_path == ("retry", "retry", "retry")
    assert run.decisions[-1].path == graph.last_path
    assert run.decisions[-1].calls == ("actor", "actor")


def test_bad_second_action_prevents_first_action_and_preserves_partial_path():
    graph = GraphHarness({"run": lambda c: [PICK, Action("unknown")]}, start="run")
    with Agent(ModelRouter({}), graph, Tabletop()) as agent:
        with pytest.raises(ContractError, match="Unknown tool"):
            agent.run(Tabletop.task)
        assert not agent.last_episode.steps and agent.env.held is None
        assert graph.last_path == ("run",)


@pytest.mark.parametrize("result", [None, [], {}, b"x", [None], [PICK, PLACE], PICK])
def test_bad_terminal_result(result):
    graph = GraphHarness({"start": lambda c: result}, start="start")
    with pytest.raises(ContractError, match="actions"):
        graph.decide(_turn(remaining=1), ModelRouter({}))
    assert graph.last_path == ("start",)


def test_unknown_destination_does_not_leak_free_text_or_pollute_the_path():
    graph = GraphHarness({"start": lambda c: "private model reply"}, start="start")
    with pytest.raises(ContractError, match="unknown node") as err:
        graph.decide(_turn(), ModelRouter({}))
    assert "private" not in str(err.value)
    assert graph.last_path == ("start",)


@pytest.mark.parametrize("name", [None, 1, "", " team", "..", "a/b", "a\n", "a" * 65])
def test_reject_invalid_model_and_node_identifiers(name):
    with pytest.raises(ContractError):
        validate_name(name)
    with pytest.raises(ContractError):
        GraphHarness({name: lambda c: [PICK]}, start=name)
    with pytest.raises(ContractError):
        ModelRouter({name: ModelRouter({})})


@pytest.mark.parametrize("max_hops", [None, 0, -1, 1.5, True])
def test_validate_hop_budget(max_hops):
    with pytest.raises(ValueError, match="max_hops"):
        GraphHarness({"start": lambda c: [PICK]}, start="start", max_hops=max_hops)


def test_invalid_graph_registration_and_routing():
    with pytest.raises(ContractError, match="start"):
        GraphHarness({}, start="start")
    with pytest.raises(ContractError, match="callable"):
        GraphHarness({"start": None}, start="start")
    with pytest.raises(ContractError, match="propose"):
        ModelRouter({"alias": object()})
    with pytest.raises(ContractError, match="Unknown model"):
        ModelRouter({}).propose(Request(_turn(), role="missing"))
    graph = GraphHarness({"first": lambda c: c.ask("alias", c.turn)}, start="first")
    with pytest.raises(ContractError, match="Request"):
        graph.decide(_turn(), ModelRouter({}))
