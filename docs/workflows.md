# Run or edit a workflow

[Share a workflow](sharing.md) · [Explore official workflows](https://github.com/xingxiaoyang-888/RoboChord-Hub/tree/main/official) · [Compare six design choices](design.md)

A workflow is a YAML or JSON mapping. Choose `harness` and `environment`, then supply a `model` or a set of named `models` for graph and local harnesses. The `task` and `evaluation` sections are optional. The SDK reads data only. No YAML field imports code or resolves environment variables. Start with the [offline sorting file](../configs/tabletop.yaml).

```bash
python -m pip install -e .
robochord workflow configs/tabletop.yaml --check
robochord workflow configs/tabletop.yaml --out runs/sort
```

`--check` validates structure, budgets and known component combinations without opening the simulator, loading weights or making network requests. It cannot check the installed SDK, external model features, checkpoint transforms or task availability. Each run uses a new or empty output directory. Skip `--out` for summaries on the console.

## Recipes

| Configuration | Preparation | What to run |
| --- | --- | --- |
| [Conditional graph](../configs/graph.yaml) | Core | `robochord workflow configs/graph.yaml --out runs/graph` |
| [Custom simulator, memory and scoring](../configs/lab.yaml) | Core and [local bindings](../examples/lab.py) | `python examples/lab.py --out runs/lab` |
| [One policy across robots](../configs/embodiment.yaml) | `pip install -e ".[sim]"` | `robochord workflow configs/embodiment.yaml --out runs/body` |
| [Sorting](../configs/tabletop.yaml) | Core | `robochord workflow configs/tabletop.yaml` |
| [System 2/1/0](../configs/system210.yaml) | Core | `robochord workflow configs/system210.yaml --out runs/loop` |
| [Feedback control](../configs/system210-reach.yaml) | `pip install -e ".[sim]"` | `robochord workflow configs/system210-reach.yaml --out runs/reach` |
| [Vision planner and OpenPI](../configs/system210-vla.yaml) | Supply service and policy [bindings](system210.md#connect-a-vision-planner-and-openpi) | `robochord workflow configs/system210-vla.yaml --check` |
| [Three roles](../configs/hierarchy.yaml) | Core and the three Python bindings in [hierarchy.py](../examples/hierarchy.py) | `python examples/hierarchy.py --out runs/team` |
| [Five Fetch skills](../configs/pick.yaml) | `pip install -e ".[sim,video]"` and an OpenGL context | `robochord workflow configs/pick.yaml --out runs/pick` |
| [Local VLM](../configs/vision.yaml) | [Vision environment](vision.md), local snapshot and OpenGL | `robochord workflow configs/vision.yaml --vision-dir /path/to/snapshot --out runs/vision` |
| [Panda reach](../configs/pybullet.yaml) | `pip install -e ".[bullet]"` on Linux | `robochord workflow configs/pybullet.yaml --out runs/panda` |
| [ManiSkill](../configs/maniskill.yaml) | [Dedicated PyTorch environment](backends.md#maniskill-3) | `robochord workflow configs/maniskill.yaml --out runs/mani-panda` |
| [Isaac Lab](../configs/isaaclab.yaml) | [Isaac Sim with Isaac Lab](backends.md#isaac-lab-on-isaac-sim) | `python -m robochord workflow configs/isaaclab.yaml --out runs/franka` |
| [VLM, VLA and verifier](../configs/remote-vla.yaml) | Supply service IDs, endpoints and a trained policy with transforms | Validate with `robochord workflow configs/remote-vla.yaml --check`, then bind the executor in Python |

## Choose a harness

- `type: graph` takes a mapping of named `models` and a [decision graph](graphs.md). Set `start`, `nodes` and an optional `max_hops` bound. A graph can contain cycles and rule-only branches.
- `type: local` takes a `name` to resolve a caller-supplied harness. Use one `model` or route named `models` by request role.
- `type: stepwise` requests a single structured action. `type: chunked` additionally requires a positive `chunk`. The last request shrinks to fit the remaining step budget.
- `type: json` pairs with `mode: text` for an HTTP service or a local proposer returning JSON text. Native tools use `mode: tools`, the default.
- `type: skills` exposes the five [Fetch skills](../src/robochord/pick.py) for `mujoco/pick`. Use `SkillHarness` in Python to define a new vocabulary.
- `type: system210` schedules an optional `system2.model` planner, the top-level `model` as System 1 and a System 0 controller. You may put the policy under `harness.system1.model` instead. The scheduler can interrupt target buffers and overlap planning with feedback control. See [rates, events and controllers](system210.md).
- `type: hierarchical` uses the top-level model as a planner. It calls `delegate(instruction)` once. The mandatory `executor` model gets that instruction as its task and proposes up to `chunk` native actions. An optional `verifier` sees the original task, current observation and proposed subtask and actions. It can approve the sequence or reject it before the first simulator step. `retries` limits replanning after explicit rejection and defaults to zero. Protocol and transport failures propagate immediately.

All roles use the same episode call budget. In hierarchical mode, a rejection can cost three calls with zero executed actions. On a retry the planner receives the rejected plan in the observation. Every accepted subtask appears as the decision's `skill`. The ordered `roles` list includes all calls, even those spent on rejected attempts. The recorded steps contain only executed actions. For new tasks the verifier should be validated independently.

## Select a model

Use `provider: demo` for a reference controller and `provider: zero` for a continuous interface check. For [remote models](providers.md), use one of the five protocol names with `name`, `base_url` and optionally `timeout` and `mode`. An example with a local function-calling service follows.

```yaml
model:
  provider: ollama
  name: replace-with-installed-model
  base_url: http://127.0.0.1:11434/api
harness: {type: stepwise}
environment: {backend: tabletop}
evaluation: {max_calls: 8, max_steps: 8}
```

Review every service address before running someone else's workflow. The service receives the current observation including an enabled camera. An external verifier also receives candidate actions. The workflow CLI sends no key by default. With `--auth` it looks up `ROBOCHORD_<PROVIDER>_API_KEY`, such as `ROBOCHORD_ANTHROPIC_API_KEY`. Every role with that provider uses the same key. The single-episode `run` command retains its original `ROBOCHORD_API_KEY` convention. Never embed credentials in workflow files.

## Bind Python models

A `local` factory returns a model with `propose(request)`. A `vla` factory returns arguments for [make_vla](vla.md), including an upstream policy. Use explicit keys and trusted factories. In the following function the user supplies loaded objects, including the checkpoint-specific transform from its native action representation to Fetch controls.

```python
from robochord import load_workflow, run_workflow


def run_with_openvla(policy, processor, dataset, to_fetch, model_id, critic_id, key):
    config = load_workflow("configs/remote-vla.yaml")
    config["model"]["name"] = model_id
    config["harness"]["verifier"]["name"] = critic_id
    return run_workflow(
        config,
        factories={
            "openvla": lambda: {
                "policy": policy,
                "processor": processor,
                "unnorm_key": dataset,
                "map_action": to_fetch,
            }
        },
        keys={"anthropic": key},
        output="runs/remote-vla",
    )
```

This is an integration template. Validate each controller's action units, camera assumptions and task compatibility first. An API name or model ID alone cannot define those transforms. Use `build_agent(config, factories=..., keys=...)` for a single agent in a custom experiment.

## Evaluate and inspect

Use `seeds: [2, 7]` or `seed: 2` with `episodes: 6` for consecutive seeds. The runner resets the same simulator, rebinds role adapters from the factories and starts a fresh history on each seed. Factories can share read-only weights. Reset any external mutable state yourself. The defaults are seed 0, one episode, 50 steps and no independent call cap. Set `max_calls` explicitly for paid models. The top-level `task` changes the model's instruction. The simulator goal is determined by `environment.task`.

Each seed can produce a JSON recording and an offline HTML report. With `rgb: true`, both include the camera images. `record_video: true` also writes an MP4 at 8 fps for visual inspection, including the initial frame. The playback speed does not represent the control frequency. A failure after initialization saves the executed prefix and stops the experiment. A completed experiment writes `summary.json` with package versions and per-episode summaries. For matched comparisons between independent agents see [experiments](experiments.md).

## Replace the simulator, robot interface or evaluation

To compose an environment from the [asset library](../assets/README.md), set `environment: {backend: scene, scene: stack}` or inline the scene as in [scene.yaml](../configs/scene.yaml). The task belongs to the scene. The top-level task only changes the instruction. Scene control runs at 4 Hz.

Set `environment: {backend: local, name: my_sim}` and pass `factories={"my_sim": MyEnvironment}` in Python. The factory constructs a simulator with the [environment contract](adapters.md). A top-level `task` changes the instruction passed to the model. Define the simulator goal, rewards and termination inside your backend.

Add an [embodiment](embodiment.md) to translate sensor readings and actions without changing the policy. The native simulator still validates its commands. For video from a local backend, provide JPEGs and declare `rgb: true`.

Use `evaluation.metrics` to select built-in and custom [measurements](evaluation.md). For example, `metrics: [action_switches, calls_per_step]` writes scores to each recording and aggregates them in `summary.json`. Use `robochord score trace.json` to rescore a recording offline.
