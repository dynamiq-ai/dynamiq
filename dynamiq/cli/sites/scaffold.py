"""The template of a new site, which ships inside the package so that `dynamiq site init` needs no
network and always matches the commands of its CLI."""

import json
import re
import shutil
from importlib import resources
from pathlib import Path

# Files that carry another name inside the package, since the package build would otherwise read
# them as its own.
_RENAMED = {"gitignore": ".gitignore", "dockerignore": ".dockerignore"}

GUIDE_FILE = "AGENTS.md"


class TemplateError(Exception):
    pass


def _root():
    return resources.files("dynamiq.cli.sites") / "template"


def guide() -> str:
    return (_root() / GUIDE_FILE).read_text(encoding="utf-8")


def package_name(folder: Path) -> str:
    """The npm package name for a folder: its name in lower case, with dashes for the rest."""
    name = re.sub(r"[^a-z0-9]+", "-", folder.resolve().name.lower()).strip("-")
    return name[:100] or "site"


def copy_template(target: Path) -> list[str]:
    """Copies the template into `target` and returns the paths written, relative to it.

    Raises TemplateError when `target` holds anything but a .git folder, so nothing is overwritten.
    """
    if target.exists():
        if not target.is_dir():
            raise TemplateError(f"{target} is a file.")
        if any(entry.name != ".git" for entry in target.iterdir()):
            raise TemplateError(f"{target} is not empty. Run `dynamiq site init` in a new folder.")
    target.mkdir(parents=True, exist_ok=True)

    written = []
    with resources.as_file(_root()) as source:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(source)
            relative = relative.with_name(_RENAMED.get(relative.name, relative.name))
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            written.append(relative.as_posix())

    _name_package(target, package_name(target))
    return written


def _name_package(target: Path, name: str) -> None:
    for file in ("package.json", "package-lock.json"):
        path = target / file
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        data["name"] = name
        if "" in data.get("packages", {}):
            data["packages"][""]["name"] = name
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
