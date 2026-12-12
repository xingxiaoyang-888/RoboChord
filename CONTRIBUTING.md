# Contributing

For a new experiment that works with the public API, [package your workflow](docs/sharing.md) and submit it to [RoboChord Hub](https://github.com/xingxiaoyang-888/RoboChord-Hub). Changes to the SDK, built-in examples or simulator integrations belong here. Use [Discussions](https://github.com/xingxiaoyang-888/RoboChord/discussions) for research questions, demonstrations and proposals.

Start with a reproducible script that imports the public API. For new model adapters, document the reply type and provide an offline fixture. For harnesses, show which model calls are skipped or repeated. For simulators, document observation fields, units, action limits and goal semantics.

Run these checks from a fresh Python environment at the repository root.

```bash
python -m pip install -e ".[dev,sim,chat]"
python -m ruff format .
python -m ruff check .
python -m mypy src/robochord
python -m pytest -q
python -m build
```

For an SDK-only change, install `.[dev,chat]` and run `python -m pytest -q --ignore=tests/test_sim.py`. Simulation changes should include a fixed seed and a check with rendering enabled when relevant. Use `python examples/validate_sim.py --seeds 10` to compare the [reference results](docs/validation.md). Separate changes to the reference policies from changes to the runtime so results are easier to attribute.

Keep optional dependencies out of the core import path. Do not commit API keys, local endpoints with credentials, recorded private data, simulator binaries or model checkpoints. For a change to trace semantics, document the format version and test both serialization and report generation.

Please include a fixed seed and the smallest relevant command in bug reports. For unexpected physical behavior, include the simulator ID and dependency versions. For extension design, see the [adapter guide](docs/adapters.md).

For each new backend, provider or model family, add a small interface test with no credentials. Record any live verification separately in [validation](docs/validation.md), including the versions, inputs, control mapping and goal criterion. Put workflow recipes in `configs/`. The base SDK must be able to run `robochord workflow path/to/recipe.yaml --check` without optional physics or ML dependencies.
