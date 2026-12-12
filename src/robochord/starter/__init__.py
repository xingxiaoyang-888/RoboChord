"""An editable, completely offline example distributed in the wheel."""

from importlib.resources import files
from pathlib import Path


def create_project(directory: Path) -> None:
    """Create a new project. Never write into a directory that already exists."""
    template = files("robochord.starter")
    contents = {
        name: template.joinpath(name).read_bytes()
        for name in ("agent.py", "workflow.yaml", "README.md")
    }
    contents[".gitignore"] = b"runs/\n__pycache__/\n.env\n"
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in contents.items():
        with (directory / name).open("xb") as out:
            out.write(data)
