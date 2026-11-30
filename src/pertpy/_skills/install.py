from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SKILL_NAME = "pertpy"
_AGENT_ROOTS: Mapping[str, tuple[str | None, str]] = {
    "claude": ("CLAUDE_CONFIG_DIR", "~/.claude"),
    "codex": (None, "~/.agents"),
    "agents": (None, "~/.agents"),
}
AGENTS = (*_AGENT_ROOTS, "claude-science")


def source_dir() -> Path:
    """Return the skill directory that ships inside the package."""
    source = Path(str(resources.files("pertpy._skills").joinpath("data")))
    if not (source / "SKILL.md").is_file():
        raise RuntimeError(f"packaged skill data is missing: {source}")
    return source


def _claude_science_skills_dir() -> Path:
    root = Path("~/.claude-science").expanduser()
    active_org_path = root / "active-org.json"
    try:
        active_org = json.loads(active_org_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"cannot resolve the Claude Science active organization from {active_org_path}; pass --dest instead"
        ) from error
    org_uuid = active_org.get("org_uuid") if isinstance(active_org, dict) else None
    if not isinstance(org_uuid, str) or not org_uuid or Path(org_uuid).name != org_uuid or org_uuid in {".", ".."}:
        raise ValueError(f"invalid Claude Science org_uuid in {active_org_path}; pass --dest instead")
    return root / "orgs" / org_uuid / "skills"


def resolve_dest(agent: str | None, dest: Path | None) -> Path:
    """Resolve the directory to install the skill into.

    Args:
        agent: Agent framework whose skills directory is used, one of :data:`AGENTS`.
        dest: Exact directory to install into, which takes precedence over `agent`.

    Returns:
        The directory that will hold `SKILL.md`.
    """
    if dest is not None:
        return dest.expanduser()
    if agent is None:
        raise ValueError(f"pass --agent {{{','.join(AGENTS)}}} or --dest to choose where to install")
    if agent == "claude-science":
        return _claude_science_skills_dir() / SKILL_NAME
    variable, fallback = _AGENT_ROOTS[agent]
    root = os.environ.get(variable) if variable is not None else None
    return Path(root or fallback).expanduser() / "skills" / SKILL_NAME


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(item.relative_to(root)): item.read_bytes() for item in root.rglob("*") if item.is_file()}


def main(argv: Sequence[str] | None = None) -> int:
    """Install the skill bundled with pertpy into an agent's skills directory.

    This is the entry point of the `pertpy-install-skills` command.

    Args:
        argv: Command line arguments, defaulting to those of the running process.

    Returns:
        The exit code, 0 on success.
    """
    parser = argparse.ArgumentParser(
        prog="pertpy-install-skills",
        description="Install the pertpy skill bundled with this package into an agent's skills directory.",
    )
    parser.add_argument("--agent", choices=AGENTS, help="agent framework to install into")
    parser.add_argument("--dest", type=Path, help="exact directory to install into, overrides --agent")
    parser.add_argument("--force", action="store_true", help="replace an installed skill that differs")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="only report whether the installed skill is up to date")
    action.add_argument("--print-path", action="store_true", help="print the location of the bundled skill and exit")
    args = parser.parse_args(argv)

    try:
        source = source_dir()
        if args.print_path:
            print(source)
            return 0
        dest = resolve_dest(args.agent, args.dest)
        is_skill = (dest / "SKILL.md").is_file()
        if is_skill and _snapshot(source) == _snapshot(dest):
            print(f"{SKILL_NAME} skill at {dest} is up to date")
            return 0
        if args.check:
            state = "differs from the bundled copy" if dest.exists() else "is not installed"
            print(f"{SKILL_NAME} skill at {dest} {state}", file=sys.stderr)
            return 1
        if dest.exists():
            if not args.force:
                raise ValueError(f"{dest} already exists and differs; pass --force to replace it")
            if not is_skill:
                raise ValueError(f"{dest} is not a skill directory; refusing to replace it")
            shutil.rmtree(dest)
        shutil.copytree(source, dest)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"installed the {SKILL_NAME} skill to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
