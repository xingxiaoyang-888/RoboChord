# Share a workflow

[简体中文](sharing.zh-CN.md) · [Workflow reference](workflows.md) · [Card schema](workflow-card.schema.json) · [RoboChord Hub](https://github.com/xingxiaoyang-888/RoboChord-Hub)

Share a single design choice other researchers can reproduce. Describe what you changed,
which inputs you kept fixed and the decision to inspect in the replay.

## Package a recipe

From the RoboChord repository root, install the current checkout and create a draft.
The example uses the offline graph that calls a policy to pick a block and places
the held block by rule.

```bash
python -m pip install -e .
robochord share init configs/graph.yaml drafts/feedback-sort --title "Sort with feedback" --author "Example Lab" --summary "Use a policy for picks and a rule for placement." --profile core --tag graph --tag tabletop
robochord share check drafts/feedback-sort
robochord workflow drafts/feedback-sort/workflow.yaml --out runs/feedback-sort
```

The first decision in `runs/feedback-sort/seed-7.html` calls the picker. The next
decision places the held block without another call. Edit the generated README
with your observation, comparison, dependencies, tested RoboChord commit and
limitations. Replace the example author with your public name or team.

Use `--derived-from parent-id` for a variation. Credit the parent in the README,
explain the difference and keep its ID intact. Submit only the new bundle
to the [Hub](https://github.com/xingxiaoyang-888/RoboChord-Hub) following its contribution guide.

## Bundle format v1

A new or empty folder takes the workflow ID as its name. Use exactly three
non-empty UTF-8 regular files without symbolic links or subdirectories.

| File | Size limit | Contents |
| --- | ---: | --- |
| `card.json` | 16 KiB | Metadata for discovery and attribution |
| `workflow.yaml` | 128 KiB | A complete [workflow](workflows.md), with the seed and step budget specified |
| `README.md` | 128 KiB | Design, conditions, reproduction steps, observations and limits |

The [schema](workflow-card.schema.json) specifies lengths and required fields.
Use lowercase letters and digits joined by single hyphens for IDs and tags.
Provide one to eight unique tags. The optional `derived_from` is a different
workflow ID. Only submit material you can share under the MIT license.

```json
{
  "schema_version": 1,
  "id": "feedback-sort",
  "title": "Sort with feedback",
  "author": "Example Lab",
  "summary": "Use a policy for picks and a rule for placement.",
  "license": "MIT",
  "profile": "core",
  "tags": ["graph", "tabletop"]
}
```

Set `evaluation.seed` (optionally with `episodes`) or `evaluation.seeds`.
Use at most 100 episodes and set `evaluation.max_steps` to 1–10,000.
Keep recordings and generated artifacts outside the bundle.

| Profile | Environment | Requirements |
| --- | --- | --- |
| `core` | `tabletop` | Base installation, offline |
| `sim` | `mujoco` or `scene` | The `sim` extra. RGB requires a working renderer |
| `external` | Any supported backend | Document additional resources and trusted bindings |

For `core` and `sim`, use only `demo` or `zero` where supported, built-in
controllers, harnesses and metrics. Choose `external` for remote endpoints,
local factories, custom metrics, video recording, UR5e files and other optional
backends. Describe the extra setup in the README. Keep code, weights and
credentials outside the bundle.

## Review before running

`robochord share check PATH` returns the card after checking layout, metadata,
YAML structure, profile and budgets. It rejects common credential patterns,
including some in comments. It never executes the submitted workflow, calls
endpoints or loads models. It cannot verify every secret, dependency, contact
outcome or research claim. Review the actual files before running a submission,
especially any endpoint that could receive observations or API credentials.

Python callers can use `check_bundle(path)` and `create_bundle(...)` from
[robochord.sharing](../src/robochord/sharing.py).
