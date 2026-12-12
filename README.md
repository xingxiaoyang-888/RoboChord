<h1 align="center">RoboChord</h1>

<p align="center"><strong>Build your own embodied intelligence.</strong></p>

<p align="center">
  <a href="https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml"><img alt="Checks" src="https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml/badge.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-34526a"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-445044"></a>
</p>

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#build-your-agent"><strong>Build Your Agent</strong></a> ·
  <a href="#model-zoo">Model Zoo</a> ·
  <a href="#simulators">Simulators</a> ·
  <a href="assets/README.md">Assets</a> ·
  <a href="https://github.com/xingxiaoyang-888/RoboChord-Hub">Workflow Hub</a> ·
  <a href="https://github.com/xingxiaoyang-888/RoboChord/discussions">Discussions</a> ·
  <a href="#examples">Examples</a> ·
  <a href="docs/validation.md">Validation</a>
</p>

**Design how your robot turns observations into actions.**

RoboChord is an open-source Python framework for embodied AI research. Build an agent from three interchangeable components — **a model, a harness and a simulation environment**.

Your harness decides when to call a model, how to turn its output into robot commands and when to replan. Replay each decision and compare different designs on the same task.

[Run on CPU without model weights](#quickstart) · [Connect models in a graph](docs/graphs.md) · [Write your own loop](#write-the-loop-in-python)

![Four model options feed a custom harness. Two policies propose blocks in order. The selector can request a new plan. A held block goes straight to the controller.](docs/media/architecture.png)

*Blue paths carry proposals, the dashed orange path requests a new plan, and teal shortcuts skip policy calls.*

## Quickstart

Install from `main` with Python 3.10+ and Git. The starter runs offline on a CPU after installation. It needs no API key, checkpoint or physics engine.

```bash
python -m pip install "git+https://github.com/xingxiaoyang-888/RoboChord.git@main"
robochord init my-agent
cd my-agent
python agent.py
```

Open `runs/first/seed-7.html`. In **D1**, the model selects a color and the gripper picks up the coral block. In **D2**, the harness checks what the gripper actually holds and places it without another model call.

**What if the agent commits to both actions before seeing the result of the first?** Change the return line of `pick()` in [`agent.py`](src/robochord/starter/agent.py).

```diff
-    return [Action("pick", {"block": color})]
+    return [Action("pick", {"block": color}), Action("place", {"bin": color})]
```

Run `python agent.py --out runs/paired` and compare the two timelines.

| Replay | First decision | When the harness sees feedback | Decisions | Model calls |
| --- | --- | --- | ---: | ---: |
| `runs/first/seed-7.html` | Pick | After picking | 6 | 3 |
| `runs/paired/seed-7.html` | Pick and place | After placing | 3 | 3 |

Both agents take six steps. Only the first can change its placement in response to what it picked up. To change **which** block comes first, replace `min` with `max` in `ChooseColor.propose` and run `python agent.py --out runs/reverse`.

<details>
<summary>Inspect the original decision graph in the offline replay</summary>

![The starter replay shows the held block, inspect → choose → pick, and six decisions on the timeline](docs/media/replay.png)

Click a decision to inspect its node path, model calls and action arguments. Use `←` and `→` to step, hold `Shift` to jump between decisions, and press `F` to expand the scene. **Export JSON** includes recorded camera frames. Inspect recordings before sharing them.

</details>

## Architecture

[`Agent(model, harness, env)`](src/robochord/runtime.py) connects three [Python protocols](src/robochord/contracts.py). Your classes can implement them directly, without inheriting a base class.

| Component | Interface | What you decide |
| --- | --- | --- |
| **Model** | `propose(request) → T` | The reply type. A color, text, predicted states and action sequences are all valid if the harness understands them. |
| **Harness** | `decide(turn, model) → Sequence[Action]` | What each model sees, whether to call it at all, how to resolve disagreements and how many actions to commit. |
| **Environment** | `tools`, `reset`, `step`, `close` | What the robot observes, which actions it accepts, how the world changes and when the task ends. |

The runner checks actions against the environment's tools, enforces step and model-call budgets, and records the episode. Route requests through the supplied model so they count toward the budget.

## Build your agent

Start with the part you want to change. Keep the rest of the experiment fixed.

[Explore the six design choices](docs/design.md) or run `python examples/freedom.py --out runs/freedom` from the repository root. The experiment saves one baseline, five controlled variations and an offline comparison of the recordings.

| Design choice | Research question | Where to start |
| --- | --- | --- |
| **Model** | Can a vision model plan while a VLA proposes motions? | [Bind a planner and a policy](docs/system210.md#connect-a-vision-planner-and-openpi) or [route named models](docs/graphs.md). |
| **Architecture** | Can two policies propose actions, share a remembered goal and retry when neither fits? | [Connect nodes](docs/graphs.md#express-your-own-control-flow-in-python) with per-decision `scratch` and per-episode `memory`. |
| **Harness** | Should a new goal interrupt actions already in the queue? | [Change the interruption rule](examples/system210.py) or [replace the entire loop](docs/graphs.md#replace-the-whole-harness). |
| **Embodiment** | Can one reaching policy drive both Fetch and Panda? | [Map sensors and actions](docs/embodiment.md) between the policy and each robot. |
| **Simulator** | What if the target disappears after the first frame? | [Define a simulator in Python](examples/lab.py) with its own dynamics, observations and termination rules. |
| **Evaluation** | How far does the robot move per model call? | [Score saved episodes](docs/evaluation.md) with your own function, without rerunning the simulator. |

### Write the loop in Python

Here the model picks the block and the harness handles placement. Run this standalone script to compare your harness with two built-in alternatives using the same rule-based policy, task and seed.

```python
from robochord import Action, Agent, Chunked, Request, Stepwise
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


class PlaceByColor:
    def decide(self, turn, model):
        held = turn.observation.state["held"]
        if held is not None:
            return [Action("place", {"bin": held})]
        return model.propose(Request(turn))


policy = DemoPolicy()
for harness in (Stepwise(), Chunked(3), PlaceByColor()):
    with Agent(policy, harness, Tabletop()) as agent:
        episode = agent.run(Tabletop.task, seed=7, max_steps=6)
    name = type(harness).__name__
    episode.report(f"runs/{name}.html")
    print(name, len(episode.decisions), episode.model_calls)
```

| Harness | Decision rule | Decisions | Model calls |
| --- | --- | ---: | ---: |
| `Stepwise()` | Ask after each observation. | 6 | 6 |
| `Chunked(3)` | Request up to three actions at a time. | 2 | 2 |
| `PlaceByColor()` | Observe every step. Ask only when the gripper is empty. | 6 | 3 |

Prefer to edit connections in a file? The starter's [workflow](src/robochord/starter/workflow.yaml) names the models and connects the nodes. Define custom logic in Python and pass it to [`run_workflow`](docs/workflows.md). A [rule-only graph](docs/graphs.md#a-data-only-graph) can use `models: {}`.

## Examples

Step through four recorded MuJoCo episodes in [Replay Lab](https://huggingface.co/spaces/RoboChord/RoboChord-Showcase), or compare the decisions behind eight official workflows in the [11 reference traces](https://huggingface.co/datasets/RoboChord/robochord-traces).

### Run the two-policy design

The [offline example](examples/compose.py) runs the center of the figure on a symbolic tabletop. Both policies see the same list of blocks. The harness asks A for the first block, then B for the last. You can run it without any of the model services or physics simulators shown on either side.

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m pip install -e .
python examples/compose.py --out runs/compose
python examples/compose.py --reverse --out runs/reverse
```

Open `runs/compose/seed-7.html`. The blocks appear as `mint, coral, indigo`. Memory holds the goal order `coral, indigo, mint`. Follow three branches on the timeline.

| Decision | Evidence | Branch taken | Action |
| --- | --- | --- | --- |
| **D1** | The policies propose `mint` and `indigo`. Neither matches the goal. | Drop both and replan. With one candidate left, skip the second round of policy calls. | `pick(coral)` |
| **D2** | The gripper holds `coral`. | Go straight from memory to the controller. | `place(coral)` |
| **D5** | Only `mint` remains on the table. | Send the sole candidate directly to the selector. | `pick(mint)` |

Compare **D1** in `runs/reverse/seed-7.html`. Both proposals stay the same. The goal changes to `mint`, so the selector accepts proposal A without replanning.

### Choose a starting point

Run these from the repository root. The first three examples use only the core installation.

| Design | Experiment | Command |
| --- | --- | --- |
| [Planner, executor and verifier](examples/hierarchy.py) | Check a proposed pick-and-place sequence before execution. | `python examples/hierarchy.py --out runs/team` |
| [System 2/1/0](docs/system210.md) | Change the goal mid-task. Compare interrupting the queue with finishing it. | `python examples/system210.py --out runs/priority` |
| [All six choices](configs/lab.yaml) | Compare two candidate moves with a dynamics model, then swap the graph for a custom harness on the same simulated rail. | `python examples/lab.py --out runs/lab` |
| [One policy, two robots](examples/embodiment.py) | Translate the same XYZ goal into different native controls. Requires [MuJoCo and PyBullet](docs/embodiment.md). | `python examples/embodiment.py --backend both` |

[More workflows](docs/workflows.md#recipes) · [Compare on matched seeds](docs/experiments.md) · [Rescore recordings](docs/evaluation.md)

## Share a workflow

Publish a design someone else can inspect and adapt. [RoboChord Hub](https://github.com/xingxiaoyang-888/RoboChord-Hub) hosts the official workflows and community contributions. Each folder contains a runnable recipe, a metadata card and a short guide.

```bash
robochord share init configs/graph.yaml drafts/my-graph --title "Feedback after each pick" --author "Your public name" --summary "Use the observed grasp to choose the next action." --profile core --tag graph --derived-from feedback-sort
robochord share check drafts/my-graph
```

Change the design, record the difference in the bundle README and open a pull request in the Hub. Both commands run locally. [Sharing guide](docs/sharing.md) · [Show a design](https://github.com/xingxiaoyang-888/RoboChord/discussions/categories/show-and-tell) · [Ask a question](https://github.com/xingxiaoyang-888/RoboChord/discussions/categories/q-a)

## Model Zoo

RoboChord provides adapters. You supply the model service or checkpoint, input preprocessing and robot-specific action transforms.

Browse the [model and dataset collections](https://huggingface.co/RoboChord) for research ideas. The table below shows what we tested.

| Interface | Options | Verification |
| --- | --- | --- |
| [Language and vision APIs](docs/providers.md) | OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Gemini generateContent and Ollama chat | Local HTTP tests with tool calls, JSON text and images. |
| [Local vision](docs/vision.md) | Transformers image-text models for skill selection | SmolVLM selected skills from a MuJoCo camera frame. |
| [VLA policies](docs/vla.md) | OpenVLA, OpenPI, SmolVLA, GR00T and Octo | Adapter tests for all five. SmolVLA also ran with real weights on synthetic inputs. |
| [Your own model](docs/adapters.md) | A Python object with `propose(request)` | Pair it with a harness that understands its return type. |

Remote services receive the observations and enabled images you send. Check camera inputs, units, action bounds and coordinate frames when moving between robots.

## Simulators

| Fetch · Pick and transport | Shadow Hand · Fingertip tracking |
| :---: | :---: |
| ![Fetch gripper moving a block to a target](docs/media/pick.gif) | ![Shadow Hand fingers moving to target positions](docs/media/hand.gif) |
| [Five skills and a planner](examples/pick_skills.py) | [A policy with 20 control outputs](src/robochord/models/hand.py) |

Both clips show recorded MuJoCo observations, slowed for inspection.

- [MuJoCo](docs/simulation.md) includes Fetch, Shadow Hand and a Humanoid interface check. [PyBullet](docs/backends.md#cpu-pybullet) provides PandaReach.
- [ManiSkill](docs/backends.md#maniskill-3) has a CPU stepping test. [Isaac Lab on Isaac Sim](docs/backends.md#isaac-lab-on-isaac-sim) has interface tests only. See the [validation record](docs/validation.md) for the exact scope.
- [Bring your own environment](docs/workflows.md#replace-the-simulator-robot-interface-or-evaluation) to reuse the same harness, recording and evaluation tools.

To study different control rates, run the [FetchReach configuration](configs/system210-reach.yaml) from the repository root.

```bash
python -m pip install -e ".[sim]"
robochord workflow configs/system210-reach.yaml --out runs/reach
```

In `runs/reach/seed-2.html`, watch the gripper move while its target stays fixed. Planning runs at 2 Hz, the policy updates targets at 5 Hz, and the controller reads feedback at 25 Hz in simulation time.

### Build a scene and compare two harnesses

| Workbench · Panda | Kitchen · two-finger gantry |
| :---: | :---: |
| ![Panda over a table with groceries](assets/workbench.png) | ![A gantry transporting a can](assets/kitchen.png) |

The [scene library](assets/README.md) includes **16 movable objects, four rooms, four articulated fixtures and six contact presets**. Choose from [six robot interfaces](assets/robots.md) with different local dependencies. Nine editable templates cover pushing, pick-and-place, stacking, insertion, sorting and joint control.

```bash
robochord assets --library --export runs/library
robochord workflow configs/scene.yaml --out runs/stepwise
robochord workflow configs/scene-chunked.yaml --out runs/chunked
python examples/panda_push.py --rgb --out runs/panda
```

The two workflows stack the same cube. Compare the decision boundaries in each `seed-7.html`. Then edit the object, surface or target in an exported `workflows/*.yaml`. The [Panda example](examples/panda_push.py) uses separate joint waypoints and records fingertip contact.

### Change the object, keep the policy

Try the same push on a pear and a carton. The [groceries subset](assets/README.md#tabletop-objects) includes **12 CC0 objects** with separate visual and collision geometry. Place them in your own MuJoCo scene with `get_object("pear").add_to(...)` or export the subset as MJCF and URDF.

```bash
robochord assets --export runs/groceries
python examples/push_object.py --object pear --rgb --out runs/pear
python examples/push_object.py --object carton --rgb --out runs/carton
```

Compare the first contact and object motion in each `seed-7.html`. Omit `--rgb` to run without a display. Dimensions and physical parameters are editable simulation defaults.

RoboChord focuses on simulation. Hardware drivers, physical deployment and model training are outside the project scope.

[Contributing](CONTRIBUTING.md) · [Design notes / 中文](docs/design.zh-CN.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
