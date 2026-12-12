"""Public workflow bundles are small data directories with no execution step."""

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

from robochord.sharing import CARD_SCHEMA, check_bundle, create_bundle

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_share_cli_roundtrip(tmp_path, capsys):
    from robochord.cli import main

    path = str(tmp_path / "held-check")
    opts = [
        "--title",
        "Feedback after grasp",
        "--author",
        "Example team",
        "--summary",
        "Inspect held object before placement.",
        "--profile",
        "core",
        "--tag",
        "graph",
        "--tag",
        "feedback",
        "--derived-from",
        "feedback-sort",
    ]
    assert main(["share", "init", str(CONFIGS / "graph.yaml"), path, *opts]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["tags"] == ["graph", "feedback"]
    assert created["derived_from"] == "feedback-sort"
    assert main(["share", "check", path]) == 0
    assert json.loads(capsys.readouterr().out) == created
    (Path(path) / "unknown.py").write_text("raise Exception", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["share", "check", path])
    assert exc.value.code == 2


def _create(tmp_path, workflow="tabletop", profile="core", **opts):
    return create_bundle(
        CONFIGS / f"{workflow}.yaml",
        tmp_path / "paired-picks",
        title="Paired picks",
        summary="比较两种控制逻辑",
        author="Example Lab",
        profile=profile,
        tags=["control", "tabletop"],
        **opts,
    )


def test_static_schema_matches_sdk():
    schema = ROOT / "docs" / "workflow-card.schema.json"
    assert json.loads(schema.read_text(encoding="utf-8")) == CARD_SCHEMA
    Draft202012Validator.check_schema(CARD_SCHEMA)


@pytest.mark.parametrize(
    ("recipe", "profile"),
    [
        ("tabletop", "core"),
        ("system210", "core"),
        ("graph", "core"),
        ("scene", "sim"),
        ("system210-reach", "sim"),
        ("embodiment", "sim"),
        ("remote-vla", "external"),
        ("lab", "external"),
    ],
)
def test_create_and_validate(tmp_path, recipe, profile):
    path = _create(tmp_path, recipe, profile, derived_from="first-picks")
    assert (path / "workflow.yaml").read_text(encoding="utf-8") == (
        CONFIGS / f"{recipe}.yaml"
    ).read_text(encoding="utf-8")
    assert ("--check" in (path / "README.md").read_text(encoding="utf-8")) == (
        profile == "external"
    )
    card = check_bundle(path)
    assert card == json.loads((path / "card.json").read_text(encoding="utf-8"))
    assert card["derived_from"] == "first-picks"
    assert card["id"] == path.name and card["summary"] == "比较两种控制逻辑"


def test_existing_files_preserved(tmp_path):
    dest = tmp_path / "paired-picks"
    dest.mkdir()
    path = _create(tmp_path)
    marker = path / "README.md"
    marker.write_text("draft", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _create(tmp_path)
    assert marker.read_text(encoding="utf-8") == "draft"


@pytest.mark.parametrize(
    ("workflow", "profile"),
    [
        ("pick", "sim"),
        ("hierarchy", "core"),
        ("pybullet", "sim"),
        ("tabletop", "sim"),
        ("scene", "core"),
        ("remote-vla", "sim"),
        ("vision", "sim"),
        ("system210-vla", "sim"),
    ],
)
def test_profiles_reject_unavailable_dependencies(tmp_path, workflow, profile):
    with pytest.raises(ValueError):
        _create(tmp_path, workflow, profile)
    assert not list(tmp_path.iterdir())


def test_check_profile_and_budgets_after_editing(tmp_path):
    root = _create(tmp_path)
    path = root / "workflow.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for ev in [
        {"max_steps": 6},
        {"seed": 2},
        {"seed": 2, "episodes": 101, "max_steps": 6},
        {"seed": 2, "max_steps": 10001},
        {"seed": 2, "max_steps": 6, "metrics": ["custom"]},
    ]:
        path.write_text(yaml.safe_dump({**data, "evaluation": ev}), encoding="utf-8")
        with pytest.raises(ValueError):
            check_bundle(root)
    for change in [
        {"harness": {"type": "local", "name": "demo"}},
        {"model": {"provider": "local", "name": "custom"}},
        {
            "environment": {
                "backend": "tabletop",
                "embodiment": {"type": "local", "name": "mapping"},
            }
        },
    ]:
        path.write_text(yaml.safe_dump({**data, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match="external"):
            check_bundle(root)
    graph = yaml.safe_load((CONFIGS / "graph.yaml").read_text(encoding="utf-8"))
    graph["harness"]["nodes"]["choose"] = {"type": "local", "name": "mine"}
    path.write_text(yaml.safe_dump(graph), encoding="utf-8")
    with pytest.raises(ValueError, match="external"):
        check_bundle(root)


def test_card_identity_and_ambiguity(tmp_path):
    root = _create(tmp_path)
    path = root / "card.json"
    card = check_bundle(root)
    for override in [
        {"id": "different"},
        {"derived_from": root.name},
        {"schema_version": True},
        {"tags": ["ref", "ref"]},
        {"author": ""},
        {"license": "other"},
        {"extra": 1},
    ]:
        path.write_text(json.dumps({**card, **override}), encoding="utf-8")
        with pytest.raises(ValueError):
            check_bundle(root)
    path.write_text('{"id":"test",' + json.dumps(card)[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        check_bundle(root)


def test_bundle_text_and_layout(tmp_path):
    root = _create(tmp_path)
    file = root / "README.md"
    for contents in ["", " ", "\x00", "a" * (128 * 1024 + 1)]:
        file.write_text(contents, encoding="utf-8")
        with pytest.raises(ValueError):
            check_bundle(root)
    file.write_text("ok", encoding="utf-8")
    (root / "extras.py").write_text("raise AssertionError()", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly"):
        check_bundle(root)


def test_linked_workflow_rejected(tmp_path):
    path = _create(tmp_path)
    workflow = path / "workflow.yaml"
    original = workflow.rename(tmp_path / "source.yaml")
    try:
        workflow.symlink_to(original)
    except OSError:
        pytest.skip("Creating links is not available for this account")
    with pytest.raises(ValueError, match="regular"):
        check_bundle(path)


@pytest.mark.parametrize(
    "secret",
    [
        "api_key: private",
        "OPENAI_API_KEY=private",
        "authorization: Bearer private",
        "https://fake:private@example.invalid",
        "password: private",
    ],
)
def test_credentials_are_not_echoed(tmp_path, secret):
    root = _create(tmp_path)
    with (root / "workflow.yaml").open("a", encoding="utf-8") as out:
        out.write("\n# " + secret + "\n")
    with pytest.raises(ValueError, match="credential") as exc:
        check_bundle(root)
    assert "private" not in str(exc.value)


def test_invalid_yaml_and_aliases(tmp_path):
    root = _create(tmp_path)
    path = root / "workflow.yaml"
    original = path.read_text(encoding="utf-8")
    for addition in ["model: {provider: demo}", "task: [", "task: !!python/tuple [1,2]"]:
        path.write_text(original + "\n" + addition, encoding="utf-8")
        with pytest.raises(ValueError, match="workflow.yaml"):
            check_bundle(root)
    path.write_text("task: &x how\nmodel: *x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="workflow.yaml"):
        check_bundle(root)
