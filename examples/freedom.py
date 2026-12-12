"""Change one design choice per rollout and rescore the saved trajectories offline."""

import argparse
import json
from pathlib import Path

from robochord import (
    Action,
    Agent,
    Chunked,
    EmbodiedEnv,
    Environment,
    Episode,
    GraphContext,
    GraphHarness,
    Harness,
    Model,
    ModelRouter,
    Observation,
    Request,
    Tool,
    Transition,
    evaluate,
)
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


class LastBlock:
    """Prefer the last visible block instead of the first."""

    def propose(self, request: Request) -> list[Action]:
        state = request.turn.observation.state
        if state["held"] is not None:
            return [Action("place", {"bin": state["held"]})]
        return [Action("pick", {"block": state["blocks"][-1]})]


def propose(ctx: GraphContext) -> list[Action]:
    return ctx.ask("model", Request(ctx.turn))


def route(ctx: GraphContext) -> str:
    return "release" if ctx.turn.observation.state["held"] else "propose"


def release(ctx: GraphContext) -> list[Action]:
    return [Action("place", {"bin": ctx.turn.observation.state["held"]})]


class SwappedChannels:
    """The policy and the native table use different color labels for the same slots."""

    swap = {"mint": "coral", "coral": "mint", "indigo": "indigo"}

    def tools(self, native: tuple[Tool, ...]) -> tuple[Tool, ...]:
        return native  # The permutation preserves both enums.

    def observe(self, native: Observation) -> Observation:
        state = native.state
        for field in ("blocks", "sorted"):
            state[field] = [self.swap[c] for c in state[field]]
        if state["held"]:
            state["held"] = self.swap[state["held"]]
        state["feedback"] = " ".join(self.swap.get(w, w) for w in state["feedback"].split())
        return native

    def act(self, action: Action, native: Observation) -> Action:
        return Action(action.name, {k: self.swap[v] for k, v in action.arguments.items()})


class MissOnce(Tabletop):
    label = "tabletop-missed-grasp"

    def reset(self, *, seed: int) -> Observation:
        self.ready = super().reset(seed=seed)
        self.miss = True
        return self.ready

    def step(self, action: Action) -> Transition:
        if self.miss and action.name == "pick":
            self.miss = False
            state = {**self.ready.state, "feedback": "Grasp missed"}
            return Transition(Observation(state), -0.1, success=False)
        return super().step(action)


def first_mint_pick(episode: Episode) -> int | None:
    """One-based step when the gripper first holds the native mint block."""
    for i, step in enumerate(episode.steps, 1):
        action = step.native_action or step.action
        if action == Action("pick", {"block": "mint"}) and step.observation.state["held"]:
            return i
    return None


def run(
    *,
    policy: Model[list[Action]] | None = None,
    harness: Harness[list[Action]] | None = None,
    env: Environment | None = None,
) -> Episode:
    model = ModelRouter({"model": policy if policy is not None else DemoPolicy()})
    if harness is None:
        harness = GraphHarness({"propose": propose}, start="propose")
    with Agent(model, harness, env if env is not None else Tabletop()) as agent:
        return agent.run(Tabletop.task, seed=7, max_steps=8, max_calls=8)


def experiment(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    branch = GraphHarness({"route": route, "propose": propose, "release": release}, start="route")
    cases = {
        "baseline": run(),
        "model": run(policy=LastBlock()),
        "architecture": run(harness=branch),
        "harness": run(harness=Chunked(2)),
        "embodiment": run(env=EmbodiedEnv(Tabletop(), SwappedChannels())),
        "simulation": run(env=MissOnce()),
    }
    scores = {}
    for name, episode in cases.items():
        path = output / f"{name}.json"
        episode.save(path)
        episode.report(path.with_suffix(".html"))
        # Evaluation changes after the agent has closed. No second rollout is needed.
        saved = Episode.load(path)
        scores[name] = {
            "steps": len(saved.steps),
            "decisions": len(saved.decisions),
            "calls": saved.model_calls,
            **evaluate(saved, {"first_mint_pick": first_mint_pick}),
        }
    report = json.dumps(scores, indent=2)
    (output / "comparison.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/freedom"))
    experiment(parser.parse_args().out)
