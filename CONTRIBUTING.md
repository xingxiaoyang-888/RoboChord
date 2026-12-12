# Contributing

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

Keep optional dependencies out of the core import path. Do not commit API keys, local endpoints with credentials, recorded private data, simulator binaries or model checkpoints. For a change to trace semantics, document the format version and test both serialization and report generation.

Please include a fixed seed and the smallest relevant command in bug reports. For unexpected physical behavior, include the simulator ID and dependency versions. For extension design, see the [adapter guide](docs/adapters.md).
