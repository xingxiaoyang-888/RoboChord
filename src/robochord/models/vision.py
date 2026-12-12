"""Local image-conditioned choice over a small set of simulation skills."""

from __future__ import annotations

import io
import math
from pathlib import Path
from string import ascii_uppercase
from typing import Any

from ..contracts import Action, ContractError, Request
from ..validation import ActionSpace


def _labels(tokenizer: Any, count: int) -> list[int]:
    # Compare next-token scores only when each option has a distinct single token.
    for prefix in (" ", ""):
        candidates = [
            tokenizer.encode(prefix + letter, add_special_tokens=False)
            for letter in ascii_uppercase[:count]
        ]
        if all(len(tokens) == 1 for tokens in candidates):
            ids = [tokens[0] for tokens in candidates]
            if len(set(ids)) == count and getattr(tokenizer, "unk_token_id", None) not in ids:
                return ids
    raise ContractError("Tokenizer must encode the option letters as distinct single tokens")


def _rgb(jpeg: bytes) -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Install Pillow for camera input") from exc
    try:
        with Image.open(io.BytesIO(jpeg)) as frame:
            if frame.format != "JPEG":
                raise ValueError("Expected JPEG")
            return frame.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ContractError("Expected a decodable JPEG observation") from None


class VisionPlanner:
    """Rank 2–26 zero-argument skills from one image, a task and skill descriptions.

    Inject a Transformers processor and image-text causal model, or load a trusted
    local snapshot. Numeric simulator state is available to the skill executor only.
    """

    def __init__(self, processor: Any, model: Any, *, label: str = "vision"):
        self.processor = processor
        self.model = model.eval()
        self.label = label
        self.last_scores: dict[str, float] = {}

    @classmethod
    def from_local(cls, path: str | Path, *, device: str = "cpu") -> VisionPlanner:
        """Load local Safetensors with native Transformers classes only."""
        root = Path(path)
        if not root.is_dir():
            raise ValueError("Provide a local vision checkpoint directory")
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Install Torch, Torchvision and Transformers as in docs/vision.md"
            ) from exc
        options: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}
        processor = AutoProcessor.from_pretrained(root, use_fast=False, **options)
        model = AutoModelForImageTextToText.from_pretrained(
            root,
            use_safetensors=True,
            dtype=torch.float32 if device == "cpu" else "auto",
            **options,
        ).to(device)
        if model.config.model_type == "idefics3":
            # A single tile avoids splitting one MuJoCo camera into many large crops.
            image_processor = processor.image_processor
            image_processor.do_image_splitting = False
            image_processor.size = image_processor.max_image_size.copy()
        return cls(processor, model, label=type(model).__name__)

    def _score(self, image: Any, prompt: str, ids: list[int]) -> list[float]:
        import torch

        message = {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
        formatted = self.processor.apply_chat_template(
            [message], tokenize=False, add_generation_prompt=True
        )
        batch = self.processor(text=[formatted], images=[image], return_tensors="pt")
        with torch.inference_mode():
            outputs = self.model(**batch.to(self.model.device), use_cache=False, logits_to_keep=1)
            return outputs.logits[0, -1, ids].float().tolist()

    def propose(self, request: Request) -> list[Action]:
        self.last_scores = {}
        turn = request.turn
        if turn.observation.image is None:
            raise ContractError("VisionPlanner requires an RGB camera observation")
        if not 2 <= len(turn.tools) <= 26:
            raise ContractError("Offer 2 to 26 possible vision skills")
        if request.max_actions < 1:
            raise ContractError("VisionPlanner needs a positive proposal horizon")
        space = ActionSpace(turn.tools)
        try:
            for tool in turn.tools:
                space.check([Action(tool.name)], 1)
        except ContractError:
            raise ContractError("Each vision skill must be callable without arguments") from None
        choices = [
            f"{letter}. {tool.name}: {tool.description}"
            for letter, tool in zip(ascii_uppercase, turn.tools, strict=False)
        ]
        prompt = "\n".join(
            [
                turn.task,
                request.instruction,
                "Which skill should the robot execute next?",
                *choices,
                "Answer with one letter.",
            ]
        )
        ids = _labels(self.processor.tokenizer, len(choices))
        scores = self._score(_rgb(turn.observation.image), prompt, ids)
        if len(scores) != len(choices) or not all(math.isfinite(x) for x in scores):
            raise ContractError("Expected one finite score per vision skill")
        self.last_scores = {
            tool.name: value for tool, value in zip(turn.tools, scores, strict=True)
        }
        winner = max(self.last_scores, key=self.last_scores.__getitem__)
        return [Action(winner)]
