"""The bundled object catalog works without starting a simulator."""

import json

import pytest

from robochord.assets import list_objects
from robochord.cli import main


def test_assets_table(capsys):
    assert main(["assets"]) == 0
    header, *rows = capsys.readouterr().out.splitlines()
    assert "Size (m" in header and "Mass (kg)" in header and "Collision" in header
    assert {row.split()[0] for row in rows} == {obj.name for obj in list_objects()}
    apple = next(obj for obj in list_objects() if obj.name == "apple")
    row = next(row for row in rows if row.startswith("apple "))
    assert " x ".join(f"{v:g}" for v in apple.size) in row
    assert row.split()[-2:] == [f"{apple.mass:g}", apple.collision]


def test_assets_json(capsys):
    assert main(["assets", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {row["name"] for row in rows} >= {"apple", "carton", "soda-can"}
    assert rows == [
        {"name": obj.name, "size": list(obj.size), "mass": obj.mass, "collision": obj.collision}
        for obj in list_objects()
    ]


@pytest.mark.parametrize("options", [[], ["--json"]])
def test_assets_export(tmp_path, capsys, options):
    target = tmp_path / "my objects"
    assert main(["assets", "--export", str(target), *options]) == 0
    result = capsys.readouterr()
    if options:
        assert str(target) in result.err
        assert len(json.loads(result.out)) == len(list_objects())
    else:
        assert str(target) in result.out
    assert (target / "README.md").is_file()
    assert (target / "catalog.json").is_file()
    for suffix in ("xml", "urdf"):
        assert (target / "objects" / "apple" / f"apple.{suffix}").is_file()


def test_assets_export_preserves_existing_files(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("local edits", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["assets", "--export", str(tmp_path)])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [readme]
    assert readme.read_text(encoding="utf-8") == "local edits"
