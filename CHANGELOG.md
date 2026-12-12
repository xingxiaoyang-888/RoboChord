# Changelog

## 0.5.0 · Unreleased

- Package workflows with `robochord share init` and validate them offline with `robochord share check`. See the [v1 card specification](docs/sharing.md) and [six independent design choices](docs/design.md).

- Build MuJoCo scenes with four stages, articulated fixtures, contact materials, a gantry and [local robot models](assets/robots.md). Run [nine workflows](assets/README.md) with interchangeable harnesses. Export the collection with `robochord assets --library --export lab`. Existing groceries commands are unchanged.
- Place [12 CC0 objects](assets/README.md) in MuJoCo, export a portable MJCF and URDF collection with `robochord assets --export`, and compare contact trajectories in the [pushing example](examples/push_object.py).
- Start an editable offline project with `robochord init my-agent`. The wheel includes a Python entry point, a workflow and a short guide.
- Compose a [decision graph](docs/graphs.md) with branches, bounded retries, per-episode memory and named models. Bring a custom harness or a local simulator through Python factories.
- Use one policy across robots with an [embodiment adapter](docs/embodiment.md). Inspect policy actions and native commands together with graph paths in the replay.
- [Score recordings offline](docs/evaluation.md) and compare custom metrics on paired seeds. Existing version 1 traces and recipes remain readable.
- Inspect symbolic scenes, camera frames and control signals in the redesigned offline viewer. Jump between decisions, expand the scene with `F` and export the recording as JSON.

## 0.4.0 · Main branch

- Add [System 2/1/0](docs/system210.md) as an optional harness. Schedule subgoals and buffered targets at different rates. Switch between periodic, event-driven and hybrid replanning, with a synchronous or background planner.
- Track absolute XYZ targets with feedback in FetchReach and PandaReach. Forward one-shot actions with `NativeControl` or register a custom controller.
- Inspect each control tick, target, buffer and planning event in offline reports. The reader still accepts existing version 1 traces.
- Compare [two interruption rules](examples/system210.py) on the same seed. Run offline and MuJoCo workflows or bind a vision planner and OpenPI through a template.

## 0.3.0 · 2026-12-12

- Select [five service protocols](docs/providers.md) by name. Both native tools and text JSON can carry a JPEG.
- Run [YAML workflows](docs/workflows.md) across seeds, with optional MP4 recordings. Compose a planner, an executor and an optional verifier. Rejected actions never reach the simulator.
- Bind five [VLA families](docs/vla.md) or use [local vision](docs/vision.md) to choose skills. Checkpoints and upstream SDKs stay in the user's environment.
- Add [PyBullet, ManiSkill and Isaac Lab](docs/backends.md) interfaces. Isaac Lab requires an existing Isaac Sim environment.
- The core now depends on PyYAML. Existing 0.2 commands remain available. Version 1 traces support an optional ordered list of model roles in each decision.

## 0.2.0 · 2026-12-12

### Model and harness workflows

- Plan with a small vocabulary of skills. `SkillHarness` checks the selected skill and the runner checks the expanded native actions. Follow a [Fetch planner](examples/pick_skills.py) or [run a small language model on CPU](docs/chat.md).
- Set `max_calls` independently of `max_steps`. Inspect a partial episode after a decision or simulator failure through `agent.last_episode`.
- Inspect a task's tools with `robochord inspect` and run [matched comparisons](docs/experiments.md) with `robochord compare` or Python factories.
- Load a version 1 JSON trace with `Episode.load` or `robochord replay`. The self-contained report links skill selections to actions, model calls, goal distance when available and the stop reason.

### Fixes and upgrade notes

- Camera capture now preserves the dynamics used by the state-only controller. Re-run older RGB experiments before comparing schedules.
- The runtime snapshots mutable observations, histories and actions. Direct simulator calls reject invalid or out-of-bounds vectors before conversion.
- HTTP adapters reject redirects, credentials in URLs, fragments and query strings. Pass the final endpoint and supply credentials separately. See [connection requirements](docs/chat.md#connect-a-service).
- Version 1 recordings from 0.1 remain readable. New fields for skills, call budgets and errors are optional. Image retention in CLI traces is opt-in via `--rgb --save-images`.

## 0.1.0 · 2026-12-12

- Introduced the typed model, harness and environment interfaces, synchronous runner, HTTP adapters, offline sorting task, four MuJoCo presets and HTML reports.
- Added the MIT license, example adapters, Chinese quickstart and continuous integration.
