"""The "Scripts" pages of the documentation site, made from the scripts' own docstrings.

Each folder of scripts/ becomes a page with a section per script: its module docstring (for a
shell script, the comment block at its top) and a link to the source. scripts/README.md is the
section's overview page (hooks.py adds it). A new script appears without any change here: GROUPS
only sets the order and the titles.

The docstrings are plain text, so they are turned into Markdown here: indented blocks (usage
lines, tables) become code blocks, a list gets the blank line it needs, and `<name>` outside code
is escaped so it is not read as HTML.
"""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

GROUPS = {
    "sim": ("Running the simulation", [
        "run_simulation_graph.py", "closed_loop.py", "unity_live.sh", "run_simulation.py",
        "play.py", "record_onboard.py"]),
    "scenarios": ("Scenarios and maps", [
        "scenario_editor.py", "render_maps.py", "rescale_map.py", "export_unity_maps.py",
        "scenario.py"]),
    "tuning": ("Controller tuning", ["heading_test.py", "identify_yaw.py"]),
    "bots": ("Bots and pilots", [
        "check_policy_topics.py", "llm_pilot.py", "check_island_task.py"]),
}
"""Folder of scripts/ -> (page title, the scripts in page order). Scripts not listed follow,
alphabetically; tests (test_*.py) come last."""

SECTION = "scripts"
"""The site folder the pages go to."""

BULLET = re.compile(r"^\s*([-*]|\d+\.) ")
SHELL = re.compile(r"^(python3?|pytest|ros2|scripts/|source|pip|docker|export|MUJOCO_GL|\./)")


def _docstring(path: Path) -> str:
    """A script's documentation: the module docstring, or a shell script's top comment block."""
    text = path.read_text()
    if path.suffix == ".py":
        return ast.get_docstring(ast.parse(text)) or ""
    lines = []
    for line in text.splitlines()[1:]:                    # after the shebang
        if not line.startswith("#"):
            break
        lines.append(line[2:] if line.startswith("# ") else line[1:])
    return "\n".join(lines).strip()


def _escape(text: str) -> str:
    """Escape `<` outside inline code, so `runs/<name>/` shows as written."""
    parts = re.split(r"(`+[^`]*`+)", text)
    return "".join(p if p.startswith("`") else p.replace("<", "&lt;") for p in parts)


def to_markdown(doc: str) -> str:
    """A plain-text docstring as Markdown."""
    lines, out, i = doc.splitlines(), [], 0
    in_list = False                                       # the last text line was a list item
    while i < len(lines):
        line = lines[i]
        indented = line.startswith("  ") and line.strip()
        if indented and not (in_list and not BULLET.match(line)) and not BULLET.match(line):
            block = []                                    # a code block: until unindented text
            while i < len(lines) and (lines[i].startswith("  ") or not lines[i].strip()):
                block.append(lines[i])
                i += 1
            while block and not block[-1].strip():
                block.pop()
            code = textwrap.dedent("\n".join(block))
            lang = "bash" if SHELL.match(code.lstrip()) else "text"
            out += ["", f"```{lang}", code, "```", ""]
            in_list = False
            continue
        if BULLET.match(line) and out and out[-1].strip() and not in_list:
            out.append("")                                # a list needs a blank line before it
        if BULLET.match(line):
            in_list = True
        elif not line.strip():
            in_list = False
        out.append(_escape(line.strip() if in_list and not BULLET.match(line) else line))
        i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def anchor(name: str) -> str:
    """The id of a script's section."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def pages(root: Path, repo_url: str) -> tuple[dict[str, str], list, dict[str, str]]:
    """The pages, their nav entries, and for every script the page and anchor that documents it.

    Args:
        root: The repository.
        repo_url: The repository on GitHub, for links to the source.

    Returns:
        Site path -> Markdown; the nav entries (after the overview page); repository path of a
        script -> "site path#anchor".
    """
    blob = repo_url.rstrip("/") + "/blob/main/"
    out, nav, where = {}, [], {}
    folders = [d.name for d in sorted((root / "scripts").iterdir()) if d.is_dir()
               and not d.name.startswith((".", "_"))]
    for folder in [*GROUPS, *[f for f in folders if f not in GROUPS]]:
        title, order = GROUPS.get(folder, (folder, []))
        found = {p.name: p for p in (root / "scripts" / folder).glob("*")
                 if p.suffix in (".py", ".sh")}
        tests = sorted(n for n in found if n.startswith("test_"))
        names = [n for n in order if n in found]
        names += sorted(n for n in found if n not in names and n not in tests) + tests
        page = f"{SECTION}/{folder}.md"
        md = [f"# {title}", "",
              f"The scripts in [`scripts/{folder}/`]({repo_url.rstrip('/')}/tree/main/scripts/"
              f"{folder}). Run them from the repository's root.", ""]
        for name in names:
            rel = f"scripts/{folder}/{name}"
            md += [f"## {name} {{#{anchor(name)}}}", "",
                   f"[`{rel}`]({blob}{rel})", "",
                   to_markdown(_docstring(found[name]) or "(No description yet.)")]
            where[rel] = f"{page}#{anchor(name)}"
        out[page] = "\n".join(md)
        nav.append({title: page})
    return out, nav, where
