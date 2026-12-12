# Let a local vision model select one Fetch skill

This example asks the model to choose between `align`, `lower` and `grasp` using a live MuJoCo camera image. It executes the chosen skill, records up to four native control steps and stops. This is one high-level decision. It does not test completion of a pick-and-place task.

## Install and run

Start in a clean Python environment at the repository root. Use matching PyTorch and Torchvision builds for the host. For a CPU-only install with Python 3.10, the following versions support the example.

```bash
python -m pip install -e ".[sim]"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install "transformers==4.57.6" safetensors
```

Download this [SmolVLM-256M-Instruct revision](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) once using the Hugging Face CLI installed with Transformers. The weights are approximately 513 MB. The example itself reads a local directory, requires OpenGL, and makes no hosted inference request.

```bash
hf download HuggingFaceTB/SmolVLM-256M-Instruct --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 --include "*.json" "*.txt" "*.safetensors" --local-dir runs/smolvlm
python examples/vision.py --model-dir runs/smolvlm --seed 2 --report runs/vision.html --trace runs/vision.json
```

Inspect the `selected` skill and the three `logits` printed by the [example](../examples/vision.py), then open `runs/vision.html`. `budget` or `call_budget` is expected if the environment has not reached the goal. For a Linux workstation with Xvfb installed, prefix the Python command with `xvfb-run -a`.

## Observed behavior

With seed 2 and the pinned checkpoint on CPU, the [three-skill example](../examples/vision.py) scored `align` at 10.39, `lower` at 10.34 and `grasp` at 13.21. The gripper closed for three steps before the controller requested another decision and reached `call_budget`. The object remained on the table and the episode recorded `success=false`. The weights matched the [published SHA-256](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/model.safetensors).

A second inference on the same initial image with choices in reverse order picked `align`. Both choices were in the third position. This sensitivity to option order limits what the run can tell us about visual grounding. The [YAML workflow](../configs/vision.yaml) exposes all five skills and therefore presents a different choice.

## What the model sees

The adapter formats one RGB image, the task, the harness instruction and the descriptions of 2 to 26 skills with the processor's chat template. It excludes simulator coordinates, action history and success flags. It scores the next-token logits for letters A, B, C and so on, preferring a leading space when the tokenizer supplies distinct single tokens. Each letter points to the corresponding skill in the supplied order. The largest logit wins, with ties going to the first option. The raw scores are available in `planner.last_scores`. This forced choice can select an unsuitable skill. Try permuting the choices before interpreting a choice as evidence of visual understanding.

[SkillHarness](adapters.md#give-a-planner-skills) validates the choice. The [Fetch controller](../src/robochord/pick.py) then uses numerical state to compute native actions. The planner receives an image, while the low-level controller retains state feedback. Keep the image and state in the trace when sharing a result, after reviewing them for private data.

## Reuse existing weights

```python
from robochord import Agent, SkillHarness, Stepwise
from robochord.envs import GymRobot
from robochord.models.vision import VisionPlanner
from robochord.pick import make_skills


def decide_once(processor, model):
    planner = VisionPlanner(processor, model, label="my-checkpoint")
    harness = SkillHarness(Stepwise(), make_skills()[:3])
    env = GymRobot("pick", rgb=True)
    with Agent(planner, harness, env) as agent:
        return agent.run(env.task, seed=2, max_calls=1, max_steps=4)
```

`VisionPlanner.from_local(path, device="cpu")` loads native Transformers classes and Safetensors with remote code disabled. It uses float32 on CPU. For Idefics3 checkpoints such as this SmolVLM revision, the loader uses one image tile to cap CPU memory. Injecting an existing processor preserves its own image settings. The injected model is put in evaluation mode.

Other candidates include [Qwen2.5-VL](https://huggingface.co/docs/transformers/model_doc/qwen2_5_vl) and [LLaVA](https://huggingface.co/docs/transformers/v4.57.3/model_doc/llava) checkpoints with a compatible processor and chat template. The forward method must accept `logits_to_keep=1` and return causal vocabulary logits. These families have not been validated with weights here. Use a provider adapter instead for [HTTP vision services](providers.md).
