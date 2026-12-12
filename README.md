# RoboChord

**Connect a model to a robot simulation. Change how it makes decisions. Replay what happened.**

[![Checks](https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml/badge.svg)](https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-285e6c)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-177563)](LICENSE)

[中文入门](docs/quickstart.zh-CN.md) · [Workflows](docs/workflows.md) · [LLM APIs](docs/providers.md) · [VLM](docs/vision.md) · [VLA](docs/vla.md) · [Harnesses](docs/adapters.md) · [Simulators](docs/simulation.md) · [Experiments](docs/experiments.md) · [Results](docs/validation.md)

RoboChord is a simulation-only Python SDK for robot-use agents. A **model** proposes an answer. A **harness** decides when to ask, which tools to expose and how to turn the answer into actions. An **environment** defines the action space and supplies feedback. Write any of the three as a Python class and reuse the other two.

| Fetch · Pick and transport | Shadow Hand · Fingertip tracking |
| :---: | :---: |
| ![Fetch gripper moving a block to a target](docs/media/pick.gif) | ![Shadow Hand fingers moving to target positions](docs/media/hand.gif) |
| [Five skills, one planner](examples/pick_skills.py) | [20 native controls](src/robochord/models/hand.py) |

Both clips are recorded MuJoCo observations from the offline examples. Playback is slowed for inspection.

## First run

In a fresh Python 3.10+ environment, run the symbolic sorting task. It needs no API key, GPU or simulator installation.

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m pip install -e .
robochord run tabletop --seed 7 --chunk 3 --report runs/sort.html
```

Open `runs/sort.html` locally. Click a decision in the timeline to see how a single model call becomes several actions. The built-in policy sorts three blocks in **six steps and two calls**. Remove `--chunk 3` to replan after every step.

```python
from robochord import Agent, Chunked
from robochord.envs import Tabletop
from robochord.models import DemoPolicy

with Agent(model=DemoPolicy(), harness=Chunked(3), env=Tabletop()) as agent:
    episode = agent.run(Tabletop.task, seed=7, max_steps=10, max_calls=4)

print(episode.summary())
episode.save("runs/sort.json")
```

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
| [Harnesses](docs/workflows.md#choose-a-harness) | Stepwise, chunked, JSON, skills, hierarchical | Run [a planner, executor and verifier](examples/hierarchy.py) with a shared budget |
| [Physics](docs/backends.md) | MuJoCo, PyBullet, ManiSkill, Isaac Lab on Isaac Sim | See [runtime checks and limits](docs/validation.md). Isaac Lab is contract-tested only |

Use `python examples/hierarchy.py --out runs/team` to inspect the call order of all three roles. The [remote VLA template](configs/remote-vla.yaml) shows where a language planner, a trained controller and an optional critic fit. The human choosing a checkpoint supplies its observation and action transforms.

## Choose a starting point

| I want to… | Try this |
| --- | --- |
| Decide which steps need inference | [Let a model choose a block and a rule place it](examples/custom_harness.py) |
| Run a real text model on CPU | [Rank skills with a 135M-parameter SmolLM2 checkpoint](docs/chat.md#run-a-small-checkpoint-on-cpu) |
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

On seeds 0–9, the offline Fetch pick controller reached the goal in 10/10 episodes with either schedule. Increasing the maximum chunk size from 1 to 4 reduced mean policy calls from 26.5 to 10.9. These are [small integration checks](docs/validation.md), and the controller has access to object positions.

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

Use `PlaceByColor()` in place of `Chunked(3)` in the first script. This harness makes three calls and executes six actions. A model can also return a string, a vector or a custom object when paired with a harness that understands that reply. Only validated actions cross the simulator boundary.

## Project scope

Robot drivers, physical deployment and model training are outside this repository. The default demos run locally. Chat mode sends observations and enabled images to the service you select. Give it a trusted endpoint and a per-episode `--max-calls` limit. Keep private traces out of version control.

[Contributing](CONTRIBUTING.md) · [Design / 中文](docs/design.zh-CN.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)
