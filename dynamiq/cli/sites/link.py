"""Which site a folder of code belongs to, and which version its code was made from.

The folder keeps the site's ID in `.dynamiq/site.json`, and nothing else, so the file is safe to
commit: teammates and CI jobs then push to the same site. The version is about this copy of the code
alone, so it is kept in `.dynamiq/version.json`, which git ignores.
"""

import json
from pathlib import Path

import click

MANIFEST_FILE = "dynamiq.site.yaml"
LINK_FILE = Path(".dynamiq") / "site.json"
VERSION_FILE = Path(".dynamiq") / "version.json"


def find_root(start: Path | None = None) -> Path:
    """The folder of the site's code: the nearest one from `start` up that holds the manifest or
    the link file, else `start` itself."""
    start = (start or Path.cwd()).resolve()
    for folder in (start, *start.parents):
        if (folder / MANIFEST_FILE).is_file() or (folder / LINK_FILE).is_file():
            return folder
    return start


def read_site_id(root: Path) -> str | None:
    """The site ID the folder is linked to, or None when it is not linked."""
    path = root / LINK_FILE
    if not path.is_file():
        return None
    try:
        site_id = json.loads(path.read_text()).get("site_id")
    except (json.JSONDecodeError, AttributeError) as exc:
        raise click.ClickException(
            f"{path} is not valid JSON with a site_id. Link again with `dynamiq site link`."
        ) from exc
    if not isinstance(site_id, str) or not site_id:
        raise click.ClickException(f"{path} has no site_id. Link again with `dynamiq site link`.")
    return site_id


def write_link(root: Path, site_id: str) -> Path:
    path = root / LINK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"site_id": site_id}, indent=2) + "\n")
    return path


def read_versions(root: Path) -> dict[str, str]:
    """The version that the folder's code was made from, by the site it belongs to: a folder can be
    pushed to more than one."""
    try:
        versions = json.loads((root / VERSION_FILE).read_text())
    except (OSError, ValueError):
        return {}
    return versions if isinstance(versions, dict) else {}


def write_versions(root: Path, versions: dict[str, str]) -> None:
    path = root / VERSION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(versions, indent=2) + "\n")
    ignore = path.with_name(".gitignore")
    if not ignore.exists():
        ignore.write_text(f"{VERSION_FILE.name}\n")


def resolve_site_id(site_id: str | None, root: Path) -> str:
    """The site a command acts on: `--site` (or DYNAMIQ_SITE_ID) first, then the folder's link."""
    if site_id:
        return site_id
    linked = read_site_id(root)
    if linked:
        return linked
    raise click.ClickException(
        "This folder is not linked to a site. Run `dynamiq site create --name NAME` or "
        "`dynamiq site link SITE_ID`, or pass --site."
    )
