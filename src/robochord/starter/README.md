# My embodied agent

Run `python agent.py` in this directory. Open `runs/first/seed-7.html` and click the first two decisions. Picking calls a policy and uses its answer in a custom node. Placing uses the latest observation directly.

## First experiment

1. Change `min` to `max` in `ChooseColor.propose` in `agent.py`.
2. Run `python agent.py --out runs/reverse`.
3. Compare the first selected block in the two reports. Check which metrics stayed constant.
4. Try `robochord score runs/first/seed-7.json runs/reverse/seed-7.json` to analyze both traces offline.

The `workflow.yaml` file describes connections and budgets. The Python file supplies trusted code and custom metrics. `robochord workflow workflow.yaml --check` checks the structure without loading those bindings. Run with `python agent.py` to supply them. Use a new output directory each time. Keep credentials, weights and private traces out of version control.

[Graphs and memory](https://github.com/xingxiaoyang-888/RoboChord/blob/main/docs/graphs.md) · [Robot adapters](https://github.com/xingxiaoyang-888/RoboChord/blob/main/docs/embodiment.md) · [Metrics](https://github.com/xingxiaoyang-888/RoboChord/blob/main/docs/evaluation.md)
