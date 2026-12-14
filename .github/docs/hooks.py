"""MkDocs hooks for the documentation site (mkdocs.yml).

- Adds READMEs that live next to their code as pages, so they are written once:
  src/sim_protocol/README.md and scenarios/README.md.
- Generates the "ROS system" section from the code (ros_system.py): a page
  per node, an overview, the messages and the API reference of every package
  (mkdocstrings), added to the nav after Reference.
- Generates the "Scripts" section from the scripts' docstrings (scripts_pages.py),
  with scripts/README.md as its overview, added after "ROS system".
- Rewrites relative links that leave docs/ (to code, scenario files, other
  READMEs): to the page when the target is on the site (a script: its section
  of the Scripts pages), otherwise to the file on GitHub.
"""

from __future__ import annotations

import posixpath
import re
import sys
from pathlib import Path

from mkdocs.structure.files import File

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ros_system  # noqa: E402
import scripts_pages  # noqa: E402

#: site page -> the repository file it is made from (outside docs/)
EXTRA_PAGES = {
    "python-client.md": "src/sim_protocol/README.md",
    "scenarios.md": "scenarios/README.md",
    "scripts/index.md": "scripts/README.md",
}

LINK = re.compile(r"(\]\()([^)\s]+)(\))")
FENCE = re.compile(r"^(```|~~~)", re.M)


def _root(config) -> Path:
    return Path(config.config_file_path).resolve().parent


#: site page -> Markdown generated from the code, filled by on_config
GENERATED: dict[str, str] = {}

#: repository path of a script -> "site page#anchor" of its section, filled by on_config
SCRIPTS: dict[str, str] = {}


def on_config(config):
    pages, nav, other_api = ros_system.pages(_root(config), config.repo_url)
    GENERATED.clear()
    GENERATED.update(pages)
    titles = [next(iter(item)) if isinstance(item, dict) else None for item in config.nav]
    for section, entries in other_api.items():       # e.g. the sim_protocol API under Reference
        if section in titles:
            config.nav[titles.index(section)][section].extend(entries)
    at = titles.index("Reference") + 1 if "Reference" in titles else len(config.nav)
    config.nav.insert(at, {"ROS system": nav})
    script_pages, script_nav, found = scripts_pages.pages(_root(config), config.repo_url)
    GENERATED.update(script_pages)
    SCRIPTS.clear()
    SCRIPTS.update(found)
    config.nav.insert(at + 1, {"Scripts": ["scripts/index.md", *script_nav]})
    return config


def on_files(files, config):
    root = _root(config)
    for uri, source in EXTRA_PAGES.items():
        files.append(File.generated(config, uri, abs_src_path=str(root / source)))
    for uri, content in GENERATED.items():
        files.append(File.generated(config, uri, content=content))
    return files


def _origin(src_uri: str) -> str:
    """The repository path a page comes from."""
    return EXTRA_PAGES.get(src_uri, "docs/" + src_uri)


def on_page_markdown(markdown, page, config, files):
    root = _root(config)
    blob = config.repo_url.rstrip("/") + "/blob/main/"
    tree = config.repo_url.rstrip("/") + "/tree/main/"
    here = posixpath.dirname(_origin(page.file.src_uri))
    page_dir = posixpath.dirname(page.file.src_uri)
    by_origin = {}                                        # repository path -> page
    for f in files.documentation_pages():
        by_origin["docs/" + f.src_uri] = f.src_uri          # as linked from docs/
        by_origin[_origin(f.src_uri)] = f.src_uri           # as linked from the code's READMEs

    def fix(match):
        target = match.group(2)
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith(("#", "/")):
            return match.group(0)
        path, _, anchor = target.partition("#")
        repo_path = posixpath.normpath(posixpath.join(here, path)) if path else _origin(page.file.src_uri)
        anchor = "#" + anchor if anchor else ""
        if repo_path in SCRIPTS and not anchor:          # a script: its section
            page_uri, _, script_anchor = SCRIPTS[repo_path].partition("#")
            new = posixpath.relpath(page_uri, page_dir or ".") + "#" + script_anchor
        elif repo_path in by_origin:                     # a page on the site
            new = posixpath.relpath(by_origin[repo_path], page_dir or ".") + anchor
        elif repo_path.startswith("docs/") and (root / repo_path).exists():
            return match.group(0)                         # an image or file in docs/: MkDocs copies it
        else:                                             # code, scenario files, ...: on GitHub
            base = tree if (root / repo_path).is_dir() else blob
            new = base + repo_path + anchor
        return match.group(1) + new + match.group(3)

    # leave code blocks alone: split on fences, rewrite the text between them
    parts = re.split(r"(^(?:```|~~~).*?^(?:```|~~~)[^\n]*$)", markdown, flags=re.M | re.S)
    return "".join(p if FENCE.match(p) else LINK.sub(fix, p) for p in parts)
