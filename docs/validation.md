# Validation record · 0.1.0

The following are offline integration checks. They exercise the SDK with deterministic state-based policies. They do not measure a foundation model's ability to follow instructions.

## Reproduce

```bash
python -m pip install -e ".[sim,chat,dev]"
python -m pytest -q
python examples/compare.py
python examples/validate_sim.py --seeds 10 --out runs/validation.json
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

These aggregates matched on Windows x86-64 with Python 3.10.11 and Linux x86-64 with Python 3.10.12. Both systems passed 51 tests. The Linux run installed the built wheel. Tests covered real MuJoCo state transitions, tool validation, budget enforcement, custom harnesses, trace serialization and simulated chat responses. No paid endpoint, trained VLA weights, real hardware, GPU throughput or Linux camera rendering was tested.

## Inspect the limits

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

## Dependencies

The reference stack uses Gymnasium 1.4.0, Gymnasium Robotics 1.4.2, MuJoCo 3.3.7 and NumPy 2.2.6. The simulation extra pins the first three. On the Linux validation host, MuJoCo 3.17.0 with the same Gymnasium packages failed a joint-type comparison while constructing Fetch and HandReach environments. Switching to 3.3.7 resolved the eight failing tests. Re-run both platforms before changing this pin.
