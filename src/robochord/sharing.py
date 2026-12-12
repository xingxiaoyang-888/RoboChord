"""Create and statically check data-only workflow bundles. No model or simulator runs."""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .contracts import State
from .evaluation import BUILTIN_METRICS
from .workflow import load_workflow

_FILES = {"card.json": 16 * 1024, "workflow.yaml": 128 * 1024, "README.md": 128 * 1024}
_SLUG = {"type": "string", "pattern": "^[a-z0-9]+(-[a-z0-9]+)*$", "maxLength": 64}
_TEXT = {"type": "string", "pattern": r"\S"}
CARD_SCHEMA: State = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "RoboChord workflow card v1",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "id",
        "title",
        "author",
        "summary",
        "profile",
        "license",
        "tags",
    ],
    "properties": {
        "schema_version": {"const": 1},
        "id": _SLUG,
        "title": {**_TEXT, "maxLength": 100},
        "author": {**_TEXT, "maxLength": 80},
        "summary": {**_TEXT, "maxLength": 300},
        "profile": {"enum": ["core", "sim", "external"]},
        "license": {"const": "MIT"},
        "tags": {
            "type": "array",
            "items": {**_SLUG, "maxLength": 32},
            "minItems": 1,
            "maxItems": 8,
            "uniqueItems": True,
        },
        "derived_from": _SLUG,
    },
}
_CARD = Draft202012Validator(CARD_SCHEMA)

# A last check for likely accidents, including YAML comments and prose.
_CREDENTIAL = re.compile(
    r"""(?i)(?<![a-z0-9])(?:api[_-]?key|authorization|password|private[_-]?key|secret|"""
    r"""(?:access[_-]?|auth[_-]?|hf[_-]?)?token)["']?\s*[:=]"""
    r"|\b(?:sk-|gh[pousr]_|github_pat_|hf_)[a-z0-9_-]{16,}"
    r"|\bhttps?://[^/\s]+@|\bbearer\s+[a-z0-9_.-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def _scan(text: str) -> None:
    if _CREDENTIAL.search(text):
        raise ValueError("Possible credential in bundle. Remove it and review all three files.")


def _read(path: Path, kind: str) -> str:
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_size > _FILES[kind]:
        raise ValueError(f"Expected a regular {kind} up to {_FILES[kind]} bytes")
    text = path.read_text(encoding="utf-8")
    if not text.strip() or "\x00" in text:
        raise ValueError(f"Expected non-empty text for {kind}")
    _scan(text)
    return text


def _unique(pairs: list[tuple[str, Any]]) -> State:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in card.json")
    return obj


def _card(card: State, name: str) -> None:
    error = next(_CARD.iter_errors(card), None)
    if error:
        field = ".".join(map(str, error.absolute_path)) or "metadata"
        raise ValueError(f"Invalid card.json {field} ({error.validator})")
    if card["id"] != name or card.get("derived_from") == name:
        raise ValueError("The ID must match the directory and differ from derived_from")
    fields = [*card.values(), *card["tags"]]
    if any(isinstance(s, str) and not s.isprintable() for s in fields):
        raise ValueError("Use single-line printable card fields")
    _scan(json.dumps(card, ensure_ascii=False))


def _recipe(path: Path, profile: str) -> str:
    source = _read(path, "workflow.yaml")
    try:
        config = load_workflow(path)
    except (ValueError, TypeError, LookupError, AttributeError, OverflowError, RecursionError):
        raise ValueError(
            "Invalid workflow.yaml. Inspect it with robochord workflow --check."
        ) from None
    _scan(json.dumps(config, ensure_ascii=False))
    ev = config.get("evaluation", {})
    if "seed" not in ev and "seeds" not in ev:
        raise ValueError("Specify evaluation.seed or evaluation.seeds")
    if len(ev.get("seeds", [])) > 100 or ev.get("episodes", 1) > 100:
        raise ValueError("Share at most 100 episodes per workflow")
    if not 1 <= ev.get("max_steps", 0) <= 10000:
        raise ValueError("Specify evaluation.max_steps between 1 and 10000")
    if profile == "external":
        return source

    env, h = config["environment"], config["harness"]
    backends = {"core": ("tabletop",), "sim": ("mujoco", "scene")}
    if env["backend"] not in backends[profile]:
        raise ValueError(f"Choose a compatible environment for the {profile} profile")
    # load_workflow promotes System 1 to the top-level policy.
    models = list(config.get("models", {}).values())
    if "model" in config:
        models.append(config["model"])
    if "system2" in h:
        models.append(h["system2"]["model"])
    scene = env.get("scene")
    if (
        any(m["provider"] not in ("demo", "zero") for m in models)
        or h["type"] in ("local", "hierarchical")
        or h.get("system0", {}).get("controller") == "local"
        or any(node["type"] == "local" for node in h.get("nodes", {}).values())
        or env.get("embodiment", {}).get("type") == "local"
        or (isinstance(scene, dict) and scene.get("robot") == "ur5e")
        or ev.get("record_video")
        or any(metric not in BUILTIN_METRICS for metric in ev.get("metrics", []))
    ):
        raise ValueError("Use profile external for workflows requiring additional dependencies")
    return source


def _directory(root: Path) -> None:
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or (
        hasattr(info, "st_file_attributes")
        and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Expected a bundle directory without links or junctions")


def check_bundle(directory: str | Path) -> State:
    """Return the original card after validating a v1 bundle without executing it."""
    root = Path(directory)
    _directory(root)
    if {p.name for p in root.iterdir()} != _FILES.keys():
        raise ValueError("Expected exactly card.json, workflow.yaml and README.md")
    try:
        card = json.loads(_read(root / "card.json", "card.json"), object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError):
        raise ValueError("Invalid card.json") from None
    _card(card, root.absolute().name)
    _read(root / "README.md", "README.md")
    _recipe(root / "workflow.yaml", card["profile"])
    return card


def create_bundle(
    workflow: str | Path,
    directory: str | Path,
    *,
    title: str,
    author: str,
    summary: str,
    profile: str,
    tags: list[str],
    derived_from: str | None = None,
) -> Path:
    """Create a shareable draft in a new or empty folder. Keep the source YAML comments."""
    root = Path(directory)
    card = dict(
        schema_version=1,
        id=root.name,
        title=title,
        author=author,
        summary=summary,
        license="MIT",
        profile=profile,
        tags=tags,
    )
    if derived_from is not None:
        card["derived_from"] = derived_from
    _card(card, root.name)
    recipe = _recipe(Path(workflow), profile)
    command = "--check" if profile == "external" else "--out ../runs/" + root.name
    readme = (
        f"# {title}\n\n{summary}\n\n"
        f"```bash\nrobochord workflow workflow.yaml {command}\n```\n\n"
        "<!-- Explain the design choice, dependencies, expected observation and limits. -->\n"
    )
    _scan(readme)
    files = {
        "card.json": json.dumps(card, ensure_ascii=False, indent=2) + "\n",
        "workflow.yaml": recipe,
        "README.md": readme,
    }
    root.mkdir(parents=True, exist_ok=True)
    _directory(root)
    if any(root.iterdir()):
        raise FileExistsError("Choose a new or empty bundle directory")
    for name, text in files.items():
        with (root / name).open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)
    return root
