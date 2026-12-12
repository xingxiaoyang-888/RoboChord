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
  <a href="docs/graphs.md">Decision graphs</a> ·
  <a href="docs/workflows.md">Workflows</a> ·
  <a href="docs/validation.md">Validation</a>
</p>

**Where should a foundation model sit in a robot's control loop?** It could plan the next subtask, predict what two candidate actions would do, or produce controls directly. When the gripper already holds the right block, should the agent call a model at all?

RoboChord is a Python framework for building and studying embodied agents in simulation. Keep the policy and task fixed, change how the agent makes decisions, and replay the exact step where its behavior changes. Your code lives in your own project.

[![RoboChord showing a symbolic gripper holding a coral block, the three nodes that chose it, and the six decisions in the episode](docs/media/replay.png)](docs/graphs.md)

*One decision in the offline starter. The policy returns a color. A graph node turns it into a pick action. The next decision places the block without calling the policy.*

## Quickstart

Use Python 3.10+ and Git. The starter runs offline on a CPU after installation. It needs no API key, model weights or physics engine. Install from `main` for the graph API and project generator.

```bash
python -m pip install "git+https://github.com/xingxiaoyang-888/RoboChord.git@main"
robochord init my-agent
cd my-agent
python agent.py
```

Open **`runs/first/seed-7.html`** in a browser. Select the first two decisions on the timeline.

| Decision | Path | What happened |
| --- | --- | --- |
| D1 | `inspect → choose → pick` | The gripper is empty. The policy selects coral. |
| D2 | `inspect → release` | The harness reads the held color and places the block in the matching bin. |

**Try changing one line.** In [`agent.py`](src/robochord/starter/agent.py), change `min` to `max` inside `ChooseColor.propose`. Then run `python agent.py --out runs/reverse`. The first block changes from coral to mint. Both runs still take six simulator steps and three model calls. The timeline shows a policy change that the totals miss.

Edit [`workflow.yaml`](src/robochord/starter/workflow.yaml) to change the connections. The Python entry point supplies the model, custom node and metric. YAML selects them by name.

## Six choices you control

Three interfaces connect an experiment. A **model** proposes a reply. A **harness** decides when to ask and how to turn replies into actions. An **environment** executes the actions and returns observations. The same interfaces support six different kinds of research questions.

| Change | Research question | Extension point |
| --- | --- | --- |
| **Model** | Can a second policy improve the choice of action? | [`ModelRouter`](docs/graphs.md) routes named requests to adapters with different reply types. |
| **Architecture** | Which components should exchange information or retain memory? | [Decision graphs](configs/graph.yaml) support branches, bounded loops, temporary data and episode memory. |
| **Harness** | When should a new observation interrupt the current plan? | Implement [`decide(turn, model)`](docs/adapters.md) or configure a [multi-rate loop](docs/system210.md). |
| **Embodiment** | Can one policy control both Fetch and Panda? | [`Embodiment`](docs/embodiment.md) maps sensors, tools and commands between policy and robot. |
| **Simulator** | What happens when the goal is visible only on reset? | Register a [local environment](examples/lab.py) with its own dynamics, rewards and termination conditions. |
| **Evaluation** | How much inference did the agent spend per unit of motion? | Write an [episode metric](docs/evaluation.md) and score saved traces offline. |

## Same policy, three decision loops

This standalone example keeps the sorting task, policy and seed fixed. The custom harness uses a rule whenever the gripper holds a block.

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
for loop in (Stepwise(), Chunked(3), PlaceByColor()):
    with Agent(policy, loop, Tabletop()) as agent:
        episode = agent.run(Tabletop.task, seed=7, max_steps=6)
    print(type(loop).__name__, len(episode.steps), episode.model_calls)
```

| Harness | When it asks the policy | Simulator steps | Model calls |
| --- | --- | ---: | ---: |
| `Stepwise()` | After every observation | 6 | 6 |
| `Chunked(3)` | When the previous sequence ends | 6 | 2 |
| `PlaceByColor()` | Only when the gripper is empty | 6 | 3 |

The chunked agent commits to up to three actions at a time. The custom harness reads feedback after every step while skipping inference on placement. [Compare your own harnesses](docs/experiments.md) on matched seeds.

## One experiment across all six choices

A simulated carriage sees its destination only in the first frame. One agent remembers the target, asks two policies for candidate moves and predicts the resulting positions. Another takes one short step at a time. Both use the same reverse-mounted motor and simulated rail.

Run the repository examples from a fresh checkout.

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m pip install -e .
python examples/lab.py --out runs/lab
robochord score runs/lab/lookahead/seed-7.json runs/lab/single/seed-7.json
```

On seed 7 both agents travel seven units. Lookahead takes **4 steps and 12 model calls**. The short-step policy takes **7 steps and 7 calls**. Open the HTML files next to the traces to see when the graph remembers the target and how a positive move becomes a negative motor command.

The [policies and one-step dynamics model](examples/lab.py) are deterministic Python functions. Change the [graph](configs/lab.yaml), replace the whole harness, or [rescore the recordings](docs/evaluation.md) without rerunning the simulator.

## From symbolic tasks to robot simulation

| Fetch · Pick and transport | Shadow Hand · Fingertip tracking |
| :---: | :---: |
| ![Fetch gripper moving a block to a target](docs/media/pick.gif) | ![Shadow Hand fingers moving to target positions](docs/media/hand.gif) |
| [Five skills and a planner](examples/pick_skills.py) | [A policy with 20 control outputs](src/robochord/models/hand.py) |

Both clips show recorded MuJoCo observations, slowed for inspection.

### Explore planning, policy and feedback

[System 2/1/0](docs/system210.md) is an optional harness. The [FetchReach workflow](configs/system210-reach.yaml) runs planning at 2 Hz, updates absolute XYZ targets at 5 Hz and computes feedback controls at 25 Hz in simulation time.

```bash
python -m pip install -e ".[sim]"
robochord workflow configs/system210-reach.yaml --out runs/reach
```

Open `runs/reach/seed-2.html`. Step through the first five observations. The target stays fixed while the control vector changes with the gripper position. The offline planner forwards the task and the policy reads the target from state. For a different division of labor, [bind a vision planner and OpenPI](docs/system210.md#connect-a-vision-planner-and-openpi).

### Integration guide

| Interface | What you can connect | What has been checked |
| --- | --- | --- |
| [Language and vision APIs](docs/providers.md) | OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Gemini generateContent and Ollama chat | Local HTTP fixtures cover tool calls, JSON text and image payloads. |
| [Local vision](docs/vision.md) | Transformers image-text models that rank skills | SmolVLM selected skills from a MuJoCo camera frame. |
| [VLA policies](docs/vla.md) | OpenVLA, OpenPI, SmolVLA, GR00T and Octo | Adapter tests for all five. SmolVLA also ran with real weights and synthetic inputs. |
| [Simulators](docs/backends.md) | MuJoCo, PyBullet, ManiSkill and Isaac Lab on Isaac Sim | MuJoCo and PyBullet rollouts, a ManiSkill CPU stepping test, and interface tests for Isaac Lab. |

Supply checkpoint-specific preprocessing and action transforms. Check units, coordinate frames, camera inputs and control rates when changing robots. See the [validation record](docs/validation.md) for the scope of each test.

## Inspect and share a run

- **Overview** follows the selected action, graph path or control tick. Click the plot to seek.
- **Decision** shows model call order, exact action arguments and any translated native command.
- **Observation** shows the state at the selected step. **Run** lists the configuration and recorded metrics.
- Press `Space` to play, `←` or `→` to step, `Shift` with an arrow to jump between decisions, and `F` to expand the view.

Reports are self-contained HTML. **Export JSON** includes any recorded camera frames. Use `robochord replay trace.json --report review.html` to regenerate a report. Review recordings before sharing them. Remote model services receive the observations and enabled images sent to them.

RoboChord focuses on simulation. Robot drivers, physical deployment and model training are outside the project's scope.

[Contributing](CONTRIBUTING.md) · [Design notes / 中文](docs/design.zh-CN.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
