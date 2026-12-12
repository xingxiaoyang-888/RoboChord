# RoboChord

**Build your own embodied intelligence.**

[![Checks](https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml/badge.svg)](https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-285e6c)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-177563)](LICENSE)

[中文入门](docs/quickstart.zh-CN.md) · [Decision graphs](docs/graphs.md) · [Embodiments](docs/embodiment.md) · [Metrics](docs/evaluation.md) · [System 2/1/0](docs/system210.md) · [Workflows](docs/workflows.md) · [LLM APIs](docs/providers.md) · [VLM](docs/vision.md) · [VLA](docs/vla.md) · [Harnesses](docs/adapters.md) · [Simulators](docs/simulation.md) · [Experiments](docs/experiments.md) · [Validation](docs/validation.md)

RoboChord is a Python toolkit for building and studying embodied agents in simulation. Connect models, decide how they collaborate, and inspect the path from each observation to the executed robot command. You can replace every component from your own project.

| Fetch · Pick and transport | Shadow Hand · Fingertip tracking |
| :---: | :---: |
| ![Fetch gripper moving a block to a target](docs/media/pick.gif) | ![Shadow Hand fingers moving to target positions](docs/media/hand.gif) |
| [Five skills, one planner](examples/pick_skills.py) | [20 native controls](src/robochord/models/hand.py) |

Both clips are recorded MuJoCo observations from the offline examples. Playback is slowed for inspection.

## Start your own project

Install from this repository with Python 3.10 or later. The starter works offline on a CPU.

```bash
python -m pip install "git+https://github.com/xingxiaoyang-888/RoboChord.git@main"
robochord init my-agent
cd my-agent
python agent.py
```

Open `runs/first/seed-7.html`. Click the first two decisions to see when the agent calls the model and when it uses a rule. Edit `agent.py` to change the policy or scoring function. Edit `workflow.yaml` to change the connections. Rerun with `python agent.py --out runs/second`.

## Six independent choices

| What you control | Interface | Try it |
| --- | --- | --- |
| Models | `Model` and `ModelRouter` | [Route requests to multiple models](docs/graphs.md) |
| Architecture | Nodes, branches, loops and memory | [Compose a graph in YAML](configs/graph.yaml) |
| Harness | `decide(turn, model)` | [Replace the scheduler](examples/lab.py) or [use three rates](docs/system210.md) |
| Embodiment | Sensor, tool and action mappings | [Run one policy on Fetch and Panda](docs/embodiment.md) |
| Simulator | `Environment` and local backend factories | [Bring a simulator](docs/graphs.md#replace-the-whole-harness) or [use a physics backend](docs/backends.md) |
| Evaluation | Functions over an `Episode` | [Measure new properties of existing traces](docs/evaluation.md) |

### One question, two architectures

A simulated carriage sees its destination only on the first frame. Should the agent remember the goal and predict the effect of two proposed moves, or take a short step on every turn? [This experiment](docs/graphs.md#all-six-choices-in-one-experiment) uses all six interfaces. Run the following examples from a checkout.

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m pip install -e .
python examples/lab.py --out runs/lab
robochord score runs/lab/lookahead/seed-7.json runs/lab/single/seed-7.json
```

Open the two HTML replays for seed 7. Both controllers travel seven units. One takes fewer steps, the other calls fewer models. The report shows graph paths, model aliases and both task-level and motor-level actions. [Change the experiment](configs/lab.yaml) or [supply a new metric](docs/evaluation.md) without editing the SDK.

## Build a decision loop

Where should a foundation model sit in a robot policy? Try it as a planner, use it to produce targets, or let a single adapter handle both. Keep the same simulator and inspect each decision in a local replay.

[**System 2/1/0**](docs/system210.md) is one way to build a harness. You can replace each role independently.

```mermaid
flowchart LR
    subgraph Models
        M[LLM or VLM]
        P[VLA or local policy]
    end
    subgraph Harness
        S2[System 2 · Planning] -->|Subgoal| S1[System 1 · Policy]
        S1 -->|Buffered targets| S0[System 0 · Control]
    end
    M -.-> S2
    P -.-> S1
    S0 -->|Action| E[Environment]
    E -->|Observation| S0
    E -->|Observation| S1
    E -->|Observation| S2
```

System 2 is optional. System 1 can emit native actions or targets for a feedback controller. System 0 reads a new observation on every simulator step. For a different decision loop, implement `decide(turn, model)` or choose a [built-in harness](docs/workflows.md#choose-a-harness).

### Compare interruption rules

```bash
python examples/system210.py --out runs/priority
```

Open `runs/priority/interrupt.html` and `runs/priority/drain.html`. In both runs the planner changes priorities after sorting the first block. Select **tick 2**. With `interruptible=True` the policy replaces two buffered targets and picks mint next. With `False` it finishes the original sequence and picks indigo next. [The example](examples/system210.py) changes one flag.

For a shorter loop, try this [chunked policy](src/robochord/harnesses.py). One model call can produce up to three native actions.

```python
from robochord import Agent, Chunked
from robochord.envs import Tabletop
from robochord.models import DemoPolicy

with Agent(model=DemoPolicy(), harness=Chunked(3), env=Tabletop()) as agent:
    episode = agent.run(Tabletop.task, seed=7, max_steps=10, max_calls=4)

print(episode.summary())
episode.save("runs/sort.json")
```

### Run three rates in MuJoCo

```bash
python -m pip install -e ".[sim]"
robochord workflow configs/system210-reach.yaml --out runs/reach
```

Open `runs/reach/seed-2.html`. The [FetchReach recipe](configs/system210-reach.yaml) schedules planning at 2 Hz, absolute XYZ targets at 5 Hz and feedback at 25 Hz in simulation time. Follow one target across five observations and inspect how the control vector changes. The default planner passes through the task. [Swap in a vision planner and VLA](configs/system210-vla.yaml) using your own service and policy bindings.

## Compose an experiment

Choose the model, decision loop and simulator in one [workflow](docs/workflows.md). With a local reference planner, this [Fetch recipe](configs/pick.yaml) records the camera, the selected skills and every control step.

```yaml
model: {provider: demo}
harness: {type: skills}
environment: {backend: mujoco, task: pick, rgb: true}
evaluation: {seed: 2, max_steps: 50, max_calls: 20, record_video: true}
```

```bash
python -m pip install -e ".[sim,video]"
robochord workflow configs/pick.yaml --out runs/pick
```

Open `runs/pick/seed-2.html`, or share `seed-2.mp4`. For a machine without OpenGL use `robochord workflow configs/tabletop.yaml`. To check configuration only, pass `--check`.

### What can I connect?

| Layer | Interfaces | Evidence |
| --- | --- | --- |
| [HTTP services](docs/providers.md) | OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Gemini generateContent, Ollama chat | Five protocols, each tested with tools, text JSON and JPEG requests against local fixtures |
| [Local vision](docs/vision.md) | Transformers image-text models that can rank named skills | Local checkpoint example for SmolVLM. The skill controller uses state |
| [VLA policies](docs/vla.md) | OpenVLA, OpenPI (π₀ and π₀.₅), SmolVLA, GR00T, Octo | Five loaded-policy interfaces. SmolVLA base ran on CPU with synthetic input. Bring checkpoint-specific transforms |
| [Harnesses](docs/workflows.md#choose-a-harness) | Custom Python, decision graph, System 2/1/0, stepwise, chunked, JSON, skills, hierarchical | [Switch buffer behavior](examples/system210.py) or [review a proposed action sequence](examples/hierarchy.py) |
| [Physics](docs/backends.md) | MuJoCo, PyBullet, ManiSkill, Isaac Lab on Isaac Sim | See [runtime checks and limits](docs/validation.md). Isaac Lab is contract-tested only |

Use `python examples/hierarchy.py --out runs/team` to inspect the call order of all three roles. The [remote VLA template](configs/remote-vla.yaml) shows where a language planner, a trained controller and an optional critic fit. The human choosing a checkpoint supplies its observation and action transforms.

## Choose a starting point

| I want to… | Try this |
| --- | --- |
| Decide which steps need inference | [Let a model choose a block and a rule place it](examples/custom_harness.py) |
| Run a text model on CPU | [Rank skills with a 135M-parameter SmolLM2 checkpoint](docs/chat.md#run-a-small-checkpoint-on-cpu) |
| Connect a chat or vision model | [Choose a protocol for native function calls or text JSON](docs/providers.md) |
| Use an existing local policy | [Map its action chunks to a continuous control space](examples/policy_adapter.py) |
| Switch robot tasks | [Inspect observations, controls and success criteria](docs/simulation.md) |
| Compare workflows on matched seeds | [Create an experiment in Python or the CLI](docs/experiments.md) |

## Run a robot in MuJoCo

```bash
python -m pip install -e ".[sim]"
robochord inspect pick
python examples/pick_skills.py --seed 2 --rgb --report runs/skills.html
robochord run hand --seed 7 --rgb --report runs/hand.html
```

The [Fetch planner](examples/pick_skills.py) chooses among `align`, `lower`, `grasp`, `lift` and `carry`. `SkillHarness` shows those five tools to the planner, validates each choice and expands it into native actions. The replay shows both levels. Use the default state-based planner offline or provide a compatible chat endpoint.

The MuJoCo presets are `reach`, `pick`, `hand` and `humanoid`. The humanoid demo checks the 17-dimensional action interface with zero commands. It does not demonstrate walking. Omit `--rgb` without an OpenGL context. RGB mode adds a camera image to the numerical observation.

## Compare and replay

```bash
robochord compare pick --seeds 2 7 --chunks 1 4 --out runs/pair
robochord replay runs/pair/case-02-seed-7.json --report runs/review.html
```

Each case starts fresh. RoboChord checks that initial observations match before later cases call the model. The output directory contains `comparison.json` and one trace per case and seed. The first case is the baseline. Use a new directory for each comparison.

Use the decision timeline to find the first point where the workflows diverge. Check the observation each model received, the proposed actions and the next sensor reading. [Validation notes](docs/validation.md) describe the scope of each integration test.

## Extend the interface

```python
from robochord import Action, Model, Request, Turn


class PlaceByColor:
    def decide(self, turn: Turn, model: Model[list[Action]]) -> list[Action]:
        held = turn.observation.state["held"]
        if held:
            return [Action("place", {"bin": held})]
        return model.propose(Request(turn))
```

Use `PlaceByColor()` in place of `Chunked(3)` in the chunked Python example. This harness makes three calls and executes six actions. A model can also return a string, a vector or a custom object when paired with a harness that understands that reply. Only validated actions cross the simulator boundary.

## Project scope

Robot drivers, physical deployment and model training are outside this repository. The default demos run locally. Chat mode sends observations and enabled images to the service you select. Give it a trusted endpoint and a per-episode `--max-calls` limit. Keep private traces out of version control.

[Contributing](CONTRIBUTING.md) · [Design / 中文](docs/design.zh-CN.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)
