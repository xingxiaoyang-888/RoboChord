"""Control slots, interrupts and async planning are tested without wall-clock sleeps."""

from threading import Event, current_thread, main_thread

import pytest

from robochord import (
    Action,
    Agent,
    ContractError,
    Episode,
    GoalPlanner,
    Observation,
    ReachControl,
    Schedule,
    System210,
    SystemModels,
    Tool,
    Transition,
)


def tool(name):
    return Tool(
        name,
        name,
        {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
            "additionalProperties": False,
        },
    )


class Counter:
    tools = (tool("move"),)

    def __init__(self, signals=(), after_step=None):
        self.signals = signals
        self.after_step = after_step

    def observe(self):
        return Observation({"tick": self.t, "replan": self.t in self.signals})

    def reset(self, *, seed):
        self.t = 0
        return self.observe()

    def step(self, action):
        assert current_thread() is main_thread()
        self.t += 1
        if self.after_step:
            self.after_step(self.t)
        return Transition(self.observe(), 0.0)

    def close(self):
        pass


class Tracker:
    def targets(self, tools):
        assert tools == Counter.tools
        return (tool("target"),)

    def reset(self):
        self.updates = []

    def control(self, turn, target, *, fresh):
        t = turn.observation.state["tick"]
        if fresh:
            self.updates.append(t)
        n = target.arguments.pop("n")
        return Action("move", {"n": n - t})


class Policy:
    def __init__(self):
        self.requests = []

    def propose(self, request):
        assert request.role == "system1"
        self.requests.append(request)
        name = request.turn.tools[0].name
        return [Action(name, {"n": i + 10}) for i in range(request.max_actions)]


class Planner:
    def __init__(self, *goals):
        self.requests = []
        self.goals = iter(goals)

    def propose(self, request):
        assert request.role == "system2" and request.max_actions == 1
        assert request.turn.tools[0].name == "delegate"
        self.requests.append(request)
        return [Action("delegate", {"instruction": next(self.goals)})]


def test_no_planner_holds_target_and_reads_new_feedback():
    policy, tracker = Policy(), Tracker()
    loop = System210(tracker, control_hz=25, policy_hz=5, chunk=8)
    agent = Agent(SystemModels(policy), loop, Counter())
    episode = agent.run("track", max_steps=9, max_calls=1)
    assert episode.stop == "budget"
    assert tracker.updates == [0, 5]
    assert [r.max_actions for r in policy.requests] == [2]
    assert policy.requests[0].turn.task == "track"
    assert [s.action.arguments["n"] for s in episode.steps] == [10, 9, 8, 7, 6, 6, 5, 4, 3]
    ticks = [d.system for d in episode.decisions]
    assert [t.target.arguments["n"] for t in ticks] == [10] * 5 + [11] * 4
    assert [t.buffered for t in ticks] == [1] * 5 + [0] * 4
    assert [t.tick for t in ticks if t.fresh] == [0, 5]
    assert all(t.frequency == 25 for t in ticks)
    agent.run("again", max_steps=4)
    assert tracker.updates == [0]
    assert policy.requests[-1].max_actions == 1
    assert policy.requests[-1].turn.task == "again"


def test_non_divisor_schedule_does_not_drift():
    schedule = Schedule(control_hz=25, policy_hz=7, planner_hz=2)
    assert [t for t in range(26) if schedule.due(t, 7)] == [0, 4, 8, 11, 15, 18, 22, 25]
    assert [t for t in range(26) if schedule.due(t, 2)] == [0, 13, 25]
    assert sum(schedule.due(t, 7) for t in range(25000)) == 7000
    assert "gain=0.1" in System210(ReachControl(gain=0.1)).label


@pytest.mark.parametrize("interruptible, start", [(True, 1), (False, 3)])
def test_interrupt_or_defer_until_the_chunk_drains(interruptible, start):
    planner, policy = Planner("A", "B"), Policy()
    loop = System210(planner_hz=1, chunk=3, replanning="event_driven", interruptible=interruptible)
    env = Counter(signals=(1, 2, 3))
    ep = Agent(SystemModels(policy, planner), loop, env).run("original", max_steps=5)
    assert [r.turn.task for r in planner.requests] == ["original", "original"]
    assert "Current subgoal: A" in planner.requests[1].instruction
    assert [d.system.goal for d in ep.decisions] == ["A"] * start + ["B"] * (5 - start)
    assert policy.requests[1].turn.task == "B"
    assert len(policy.requests[1].turn.history) == start
    event = "buffer cleared" if interruptible else "goal deferred"
    assert event in ep.decisions[1].system.events


def test_refresh_same_goal_between_slots_without_resetting_clock():
    tracker, policy = Tracker(), Policy()
    loop = System210(
        tracker, control_hz=10, policy_hz=2, planner_hz=1, chunk=3, replanning="hybrid"
    )
    env = Counter(after_step=lambda t: loop.request_replan() if t == 3 else None)
    ep = Agent(SystemModels(policy, GoalPlanner()), loop, env).run("A", max_steps=11)
    assert tracker.updates == [0, 3, 5, 10]
    assert [r.max_actions for r in policy.requests] == [3, 3]
    assert "goal refreshed" in ep.decisions[3].system.events
    assert "goal unchanged" in ep.decisions[10].system.events
    assert ep.decisions[10].roles == ("system2",)


def test_no_buffer_and_per_episode_reset_after_budget_exhaustion(tmp_path):
    policy = Policy()
    loop = System210(chunk=9, planner_hz=1, action_buffer=False)
    agent = Agent(SystemModels(policy, GoalPlanner()), loop, Counter())
    ep = agent.run("task", max_steps=5, max_calls=3)
    assert ep.stop == "call_budget" and len(ep.steps) == 2
    assert all(r.max_actions == 1 for r in policy.requests)
    assert ep.decisions[-1].roles == () and ep.decisions[-1].system.target is None
    ep.save(tmp_path / "budget.json")
    assert Episode.load(tmp_path / "budget.json") == ep
    ep = agent.run("different", max_steps=2, max_calls=0)
    assert ep.decisions[0].system.goal == "" and not ep.steps
    assert agent.run("new task", max_steps=1).decisions[0].system.goal == "new task"


@pytest.mark.parametrize("invalid", ["goal", "target", "control"])
def test_validate_before_stepping(invalid):
    class BrokenPolicy(Policy):
        def propose(self, request):
            targets = super().propose(request)
            if invalid == "target":
                targets[-1] = Action("move", {"n": 123})
                request.turn.tools[0].parameters.clear()
            return targets

    class BrokenController(Tracker):
        def control(self, turn, target, *, fresh):
            return target

    models = SystemModels(BrokenPolicy(), Planner("   " if invalid == "goal" else "go"))
    agent = Agent(models, System210(BrokenController(), planner_hz=1, chunk=2), Counter())
    with pytest.raises(ContractError):
        agent.run("test", max_steps=2)
    ep = agent.last_episode
    assert ep.stop == "error" and ep.steps == ()
    assert ep.decisions[0].proposed == 0
    assert (ep.decisions[0].system.target is not None) == (invalid == "control")


def test_async_overlap_stale_result_and_budget():
    started, release = Event(), Event()
    loop = System210(planner_hz=1, mode="asynchronous", replanning="event_driven")

    class SlowPlanner(Planner):
        def propose(self, request):
            if len(self.requests) == 1:
                assert current_thread() is not main_thread()
                started.set()
                assert release.wait(5)
            return super().propose(request)

    def synchronize(t):
        if t == 2:
            # System 0 must have reached env.step while System 2 is blocked.
            assert started.wait(5)
        if t == 3:
            release.set()
        if t in (3, 4):
            loop._pending.result(timeout=5)

    env = Counter(signals=(1, 3), after_step=synchronize)
    agent = Agent(SystemModels(Policy(), SlowPlanner("A", "stale", "B")), loop, env)
    ep = agent.run("task", max_steps=5, max_calls=8)
    assert [d.system.goal for d in ep.decisions] == ["A", "A", "A", "A", "B"]
    assert "plan pending" in ep.decisions[2].system.events
    assert "stale plan discarded" in ep.decisions[3].system.events
    assert "plan returned from tick 3" in ep.decisions[4].system.events
    assert [i for i, d in enumerate(ep.decisions) if "system2" in d.roles] == [0, 1, 3]
    assert ep.model_calls == 8
    assert loop._pool is None and loop._pending is None


def test_async_skips_unusable_last_request_and_releases_worker_on_failure():
    loop = System210(planner_hz=10, mode="asynchronous")
    agent = Agent(SystemModels(Policy(), GoalPlanner()), loop, Counter())
    ep = agent.run("A", max_steps=2, max_calls=3)
    assert len(ep.steps) == 2 and ep.model_calls == 3
    ep = agent.run("B", max_steps=4, max_calls=3)
    assert len(ep.steps) == 1 and ep.stop == "call_budget"
    assert ep.decisions[-1].roles == ("system2",)
    assert loop._pool is None and loop._pending is None
    assert len(agent.run("C", max_steps=2).steps) == 2


def test_bad_background_plan_is_reported_before_use():
    loop = System210(planner_hz=10, mode="asynchronous")

    def wait_for_reply(t):
        if t == 2:
            loop._pending.result(timeout=5)

    agent = Agent(
        SystemModels(Policy(), Planner("A", "")), loop, Counter(after_step=wait_for_reply)
    )
    with pytest.raises(ContractError):
        agent.run("task", max_steps=3)
    assert agent.last_episode.stop == "error"
    assert len(agent.last_episode.steps) == 2
    assert loop._pool is None


def test_bad_connections():
    with pytest.raises(ContractError, match="NativeControl"):
        System210(control_hz=10, policy_hz=2)
    with pytest.raises(ContractError, match="planning requires"):
        System210(mode="asynchronous")
    with pytest.raises(ContractError, match="requested system role"):
        Agent(SystemModels(Policy()), System210(planner_hz=1), Counter()).run("task")
    with pytest.raises(ContractError, match="hybrid"):
        System210().request_replan()
