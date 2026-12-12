# Validation record

## Research interfaces · 0.5.0

- The [scene suite](../tests/test_scene_workflow.py) runs nine MuJoCo tasks. Grasp trials check both pads in contact, lift height and support after release. Fixture tasks command the joint directly. The [Panda example](../tests/test_panda_scene.py) checks actual finger contact against a moving brick. [Robot tests](../tests/test_asset_robots.py) use locally installed files. UR5e is run separately with the documented Menagerie revision and skips on hosts without it.
- [Tabletop objects](../assets/README.md) have [drop tests](../tests/test_asset_physics.py) in MuJoCo and PyBullet. The [push example tests](../tests/test_asset_push.py) check that a velocity-controlled paddle makes contact before the object reaches a target disk. These tests cover simulator behavior with assumed physics parameters. No hardware or grasp calibration is implied.
- [Two-policy selection](../examples/compose.py) uses deterministic policies in the symbolic tabletop. [Both test cases](../tests/test_research.py) start with the same observation. Changing the requested order makes the first decision visit the planner twice or once. The robot renders and foundation models in the overview illustration are examples of possible integrations.
- [Editable project](../tests/test_research.py) creates an independent folder, runs its agent, edits one policy and checks that the new replay starts with a different pick. The original files survive a second init attempt.
- [Local lab](../examples/lab.py) runs a partially observed carriage with a decision graph or a custom Python harness. Both use the same model registry, reverse-mounted encoder and scoring function. Its exact transition model is specific to this discrete simulator.
- [Graph tests](../tests/test_graph.py) and [workflow tests](../tests/test_graph_config.py) exercise branches, model routing, retries, hop and call limits, error recordings and episode isolation.
- [Robot interface tests](../tests/test_embodiment.py) check observation isolation, action validation, terminal flags and FetchReach. The [Linux PyBullet job](../tests/test_bullet.py) exercises the same policy on PandaReach.
- [Evaluation tests](../tests/test_evaluation.py) check offline scores, missing values, paired deltas and recovery of the original recording after a metric error.

## System 2/1/0 · 0.4.0

| Path | Check | Scope |
| --- | --- | --- |
| [Priority change](../examples/system210.py) | Same seed and models, only `interruptible` changes. Tick 2 selects mint or indigo. | Symbolic sorting with deterministic local adapters |
| [FetchReach](../configs/system210-reach.yaml) | At seed 2 the local run used 15 MuJoCo steps. Planning ran on ticks 0 and 13, and the policy updated on ticks 0, 5 and 10. | State feedback with a pass-through planner and gain 0.1 |
| [Background planning](../tests/test_system210.py) | Block a planner on a thread event, advance the control loop and supersede a stale response. Check budget exhaustion and worker shutdown. | Controlled concurrency tests, no latency benchmark |
| [Vision and action](../configs/system210-vla.yaml) | Check JPEG input, subgoal propagation and buffer invalidation in the [workflow tests](../tests/test_system_config.py). | Mock service and policy, no new checkpoint evaluation |

## Reference runs · 0.3.0

## Integration coverage

The rows below distinguish a protocol fixture, inference with a checkpoint and execution in a real physics simulator. A completed rollout can still fail its task.

| Path | What ran | Limit |
| --- | --- | --- |
| HTTP services | [Five protocols](providers.md) across two response modes against real local HTTP servers, including JPEG payloads | No paid or hosted endpoint was called |
| [Hierarchy](../examples/hierarchy.py) | Three local roles, nine calls, six actions, successful sorting on seed 7 | Deterministic rule models. Tests separately cover rejection, retry and interruption by the shared budget |
| [SmolVLM](vision.md) | One choice from three skills with a live MuJoCo frame. Seed 2 selected `grasp` and executed three controls | Closed before alignment. With all five skills in `configs/vision.yaml` the same frame yielded `carry` and four controls. Neither one-call episode reached the goal |
| [SmolVLA](vla.md) | Loaded the base weights with LeRobot. One CPU inference returned 50 finite 6D actions | Three zero-image tensors and a zero state. No simulator command was sent |
| Other VLA families | OpenVLA, OpenPI, GR00T and Octo method contracts tested with fixtures. The OpenPI-style reference fixture also drove FetchReach | No weights from these four families were evaluated |
| MuJoCo | The pick workflow on seed 2 executed 25 steps from 10 skills with RGB, MP4 and report generation | State feedback for all five skills |
| [PyBullet](backends.md#cpu-pybullet) | Linux x86-64 PandaReach with camera and `Chunked(3)`. [10/10 seeds reached the goal](panda-results.json), mean 5.3 steps | CPU reference controller, only a reach task |
| [ManiSkill](backends.md#maniskill-3) | A dedicated Linux CI job installs ManiSkill and sends three zero-control actions to the Panda in `Empty-v1` | PickCube also required a rendering device during scene construction. See the job result in [CI](https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml) |
| [Isaac Lab](backends.md#isaac-lab-on-isaac-sim) | SDK fixtures covering launch order, state, actions, auto-reset and shutdown, plus tensor conversion using CPU PyTorch | No Isaac Sim installation or working NVIDIA runtime available for a physics test |

To reproduce the Panda sweep on Linux, install `.[bullet]`, set `evaluation.seeds` in [pybullet.yaml](../configs/pybullet.yaml) to `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` and run `robochord workflow configs/pybullet.yaml --out runs/panda`. Review `summary.json` and each seed's report. See [workflows](workflows.md) for the remaining recipes.

## MuJoCo reference sweep · 0.2.0

The following are offline integration checks. They exercise the SDK with deterministic state-based policies. They do not measure a foundation model's ability to follow instructions.

### Reproduce the sweep

```bash
python -m pip install -e ".[sim,chat,dev]"
python -m pytest -q
python examples/compare.py
python examples/validate_sim.py --seeds 10 --out runs/validation.json
robochord compare pick --seeds 0 1 2 3 4 5 6 7 8 9 --chunks 1 4 --out runs/paired-pick
```

Use a fresh environment per run. The script instantiates fresh simulator and policy objects for each seed, runs without rendering and records all per-seed outcomes. The two Fetch schedules each use the same ten seeds, 0 through 9. Task success is the first positive `info["is_success"]`. Budgets are 50 steps except for the ten-step humanoid check.

| Environment | Reference policy | Harness | Success | Mean steps | Mean calls |
| --- | --- | --- | ---: | ---: | ---: |
| FetchReach-v4 | DemoPolicy | Stepwise | 10/10 | 4.0 | 4.0 |
| FetchReach-v4 | DemoPolicy | Chunked(4) | 10/10 | 3.9 | 1.6 |
| FetchPickAndPlace-v4 | DemoPolicy | Stepwise | 10/10 | 26.5 | 26.5 |
| FetchPickAndPlace-v4 | DemoPolicy | Chunked(4) | 10/10 | 25.9 | 10.9 |
| HandReach-v3 | HandReachPolicy | Stepwise | 9/10 | 21.0 | 21.0 |
| Humanoid-v5 | ZeroPolicy | Stepwise | Unscored | 10.0 | 10.0 |

The [per-seed results](validation.json) cover 60 simulator episodes on Windows x86-64, Python 3.10.11. A separate paired run reproduced both pick rows after checking the initial observations. The 123 local tests include HTTP loopback services, malformed recordings, budget stops, interruption, simulator transitions and report generation. See [CI](https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml) for cross-platform checks.

### Additional integration checks

- On seeds 2 and 7, all four presets produced matching state, actions, rewards and stops with the camera on and off. The camera adds JPEG frames. The comparison excludes images and wall-clock timings.
- `python examples/pick_skills.py --seed 2 --rgb` reached the Fetch goal with 10 skill selections and 25 executed actions. This example uses a rule-based planner with access to the block and gripper positions.
- The [local text example](chat.md#run-a-small-checkpoint-on-cpu) used a real SmolLM2 checkpoint to rank available choices in the symbolic task. Its three model calls used six forward passes. The HTTP integration tests use local fixtures. That earlier sweep used no hosted inference service or trained VLA.

### Inspect the limits

- FetchPickAndPlace ends on proximity to the goal. A held object can pass. The test checks lifting in a specific scene, with no claim of release stability.
- HandReach seeds 3 and 5 reach the goal in one step. Seed 8 reaches the environment time limit at 50 steps. Inspect both a successful and an unsuccessful episode with the commands below.
- The zero-action humanoid run checks 17 controls, finite rewards and termination handling. It provides no evidence of locomotion.
- The comparison counts policy calls, independent of their internal computation or cost. Using a larger chunk changes the state feedback schedule. The small seed set is useful for detecting regressions.
- The symbolic sorting comparison exercises two proposer implementations and two schedules. Each combination sorts all blocks in six actions. Calls drop from six to two with `Chunked(3)`.

```bash
robochord run hand --seed 7 --rgb --report runs/hand-7.html
robochord run hand --seed 8 --rgb --report runs/hand-8.html
robochord run pick --seed 2 --chunk 4 --rgb --report runs/pick.html
```

### Dependencies

The reference stack uses Gymnasium 1.4.0, Gymnasium Robotics 1.4.2, MuJoCo 3.3.7 and NumPy 2.2.6. The simulation extra pins the first three. On the Linux validation host, MuJoCo 3.17.0 with the same Gymnasium packages failed a joint-type comparison while constructing Fetch and HandReach environments. Switching to 3.3.7 resolved the eight failing tests. Re-run both platforms before changing this pin.
