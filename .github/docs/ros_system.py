"""The "ROS system" pages of the documentation site, generated from the code.

Nothing here imports the packages (the docs build has no ROS): every node is
read with `ast`. For each package under src/ that has a setup.py, each
console script whose module defines a `Node` subclass becomes a page with

- the module's and the node class's docstrings,
- the topics it publishes and subscribes to (create_publisher /
  create_subscription calls, also through small wrappers such as
  protocol_bridge's `pub(...)`; ones made inside an `if` or loop are marked
  conditional),
- its parameters: resource/parameters.yaml with the comment above each key,
  the declare_parameter calls with their comments, and the fields of a
  pydantic `Config` model in the module.

An overview page draws the nodes and the topics between them, and a messages
page lists boat_msgs/msg/*.msg with their comments.

Then the API reference: a page per module of every Python package in src/
(`::: package.module`), which mkdocstrings renders with its classes,
functions, signatures, docstrings and source, read with griffe (also without
importing). Packages that are not ROS (NON_ROS) go under another section. So a docstring, a topic or
a parameter comment changed in the code is on the site at the next build.
"""

from __future__ import annotations

import ast
import inspect
import io
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

#: Where the generated pages go on the site
SECTION = "ros"

CREATE = {"create_publisher": "pub", "create_subscription": "sub"}

#: Python packages in src/ that are not part of the ROS system: the nav section their API
#: reference goes under instead, and its title there
NON_ROS = {"sim_protocol": ("Reference", "sim_protocol API"),
           "vision_pilot": ("Vision pilot", "API reference")}


# ---------------------------------------------------------------- reading


@dataclass
class Topic:
    name: str
    msg: str
    direction: str            # "pub" or "sub"
    conditional: bool = False
    line: int = 0


@dataclass
class Param:
    name: str
    default: str = ""
    doc: str = ""


@dataclass
class RosNode:
    package: str
    executable: str
    name: str                 # the name it gives itself (super().__init__)
    cls: str
    module_path: str          # repository path of the module
    class_line: int
    module_doc: str = ""
    class_doc: str = ""
    topics: list[Topic] = field(default_factory=list)
    params: list[Param] = field(default_factory=list)
    params_file: str = ""
    readme: str = ""
    launch: list[str] = field(default_factory=list)

    @property
    def module(self) -> str:
        """Its dotted module name (controller.node)."""
        parts = Path(self.module_path).with_suffix("").parts
        return ".".join(parts[2:])                   # drop src/<package dir>/

    @property
    def slug(self) -> str:
        return self.executable

    @property
    def summary(self) -> str:
        for doc in (self.module_doc, self.class_doc):
            if doc:
                first = doc.strip().split("\n\n")[0].replace("\n", " ").strip()
                if first.startswith(self.executable + ":"):
                    first = first.split(":", 1)[1].strip()
                return first[:1].upper() + first[1:]
        return ""


def _console_scripts(setup_py: Path) -> list[tuple[str, str]]:
    """(executable, module) of each console script a setup.py declares."""
    tree = ast.parse(setup_py.read_text())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "console_scripts" and isinstance(v, ast.List):
                    for item in v.elts:
                        if isinstance(item, ast.Constant):
                            exe, _, target = item.value.partition("=")
                            out.append((exe.strip(), target.split(":")[0].strip()))
    return out


def _render_expr(node: ast.AST) -> str:
    """A topic name: a string, or an f-string with its fields as <name>."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(str(v.value))
            else:
                parts.append("<" + ast.unparse(v.value).split(".")[-1] + ">")
        return "".join(parts)
    return ""


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _is_conditional(node: ast.AST, parents: dict) -> bool:
    """Inside an if, a conditional expression or a loop of its function."""
    while node in parents:
        node = parents[node]
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.While)):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            return False
    return False


def _callee(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _topics(tree: ast.Module) -> list[Topic]:
    parents = _parents(tree)
    # Wrappers: a function whose create_* call takes the type and topic from its own arguments
    wrappers: dict[str, tuple[str, int | str, int]] = {}   # name -> (direction, type index or name, topic index)
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = [a.arg for a in fn.args.args]
        for call in ast.walk(fn):
            if isinstance(call, ast.Call) and _callee(call) in CREATE and len(call.args) >= 2:
                t, n = call.args[0], call.args[1]
                if isinstance(n, ast.Name) and n.id in args:
                    msg = args.index(t.id) if isinstance(t, ast.Name) and t.id in args else ast.unparse(t)
                    wrappers[fn.name] = (CREATE[_callee(call)], msg, args.index(n.id))

    real = {a.asname: a.name for imp in ast.walk(tree) if isinstance(imp, ast.ImportFrom)
            for a in imp.names if a.asname}          # RouteMsg -> Route
    methods = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
               and fn.args.args and fn.args.args[0].arg == "self"}
    topics = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        name = _callee(call)
        if name in CREATE and len(call.args) >= 2:
            topic = _render_expr(call.args[1])
            if topic:
                topics.append(Topic(topic, ast.unparse(call.args[0]), CREATE[name],
                                    _is_conditional(call, parents), call.lineno))
        elif name in wrappers:
            direction, msg, topic_i = wrappers[name]
            # a method's argument indices count self; a local helper (protocol_bridge's pub) is
            # conditional by nature, a method only where it is called conditionally
            is_method = name in methods
            shift = 1 if is_method else 0
            if 0 <= topic_i - shift < len(call.args):
                topic = _render_expr(call.args[topic_i - shift])
                msg_name = ast.unparse(call.args[msg - shift]) if isinstance(msg, int) else msg
                conditional = _is_conditional(call, parents) if is_method else True
                if topic:
                    topics.append(Topic(topic, msg_name, direction, conditional, call.lineno))
    for t in topics:
        t.msg = real.get(t.msg, t.msg)
    # one entry per topic and direction
    seen, unique = set(), []
    for t in sorted(topics, key=lambda t: t.line):
        if (t.name, t.direction) not in seen:
            seen.add((t.name, t.direction))
            unique.append(t)
    return unique


def _comment_above(lines: list[str], lineno: int) -> str:
    """The contiguous # comment lines directly above line `lineno` (1-based)."""
    out = []
    i = lineno - 2
    while i >= 0 and lines[i].strip().startswith("#"):
        out.insert(0, lines[i].strip().lstrip("#").strip())
        i -= 1
    return " ".join(out)


def _comments(source: str) -> dict[int, str]:
    """Line number -> the comment at the end of that line (code before it)."""
    out = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT and tok.line[:tok.start[1]].strip():
            out[tok.start[0]] = tok.string.lstrip("#").strip()
    return out


def _declared_params(tree: ast.Module, source: str) -> list[Param]:
    lines = source.splitlines()
    trailing = _comments(source)
    aliases = {"declare_parameter"}
    for node in ast.walk(tree):          # p = self.declare_parameter
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute)
                and node.value.attr == "declare_parameter"):
            aliases |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    params = []
    for call in ast.walk(tree):
        if (isinstance(call, ast.Call) and _callee(call) in aliases and call.args
                and isinstance(call.args[0], ast.Constant)):
            default = ast.unparse(call.args[1]) if len(call.args) > 1 else ""
            doc = trailing.get(call.lineno) or _comment_above(lines, call.lineno)
            params.append(Param(call.args[0].value, default, doc))
    return sorted(params, key=lambda p: [c.lineno for c in ast.walk(tree)
                                         if isinstance(c, ast.Call) and c.args
                                         and isinstance(c.args[0], ast.Constant)
                                         and c.args[0].value == p.name][0])


def _config_fields(tree: ast.Module) -> dict[str, Param]:
    """Fields of a pydantic model named Config: name -> default and description.

    The description is the Field's description=, or else the docstring after the field.
    """
    fields = {}
    for cls in tree.body:
        if not (isinstance(cls, ast.ClassDef) and cls.name == "Config"):
            continue
        for stmt, after in zip(cls.body, cls.body[1:] + [None]):
            if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
                continue
            name, default, doc = stmt.target.id, "", ""
            if isinstance(stmt.value, ast.Call) and _callee(stmt.value) == "Field":
                if stmt.value.args and not (isinstance(stmt.value.args[0], ast.Constant)
                                            and stmt.value.args[0].value is Ellipsis):
                    default = ast.unparse(stmt.value.args[0])
                for kw in stmt.value.keywords:
                    if kw.arg == "description":
                        try:
                            doc = ast.literal_eval(kw.value)
                        except ValueError:
                            doc = ""
                    elif kw.arg == "default":
                        default = ast.unparse(kw.value)
            elif stmt.value is not None:
                default = ast.unparse(stmt.value)
            if (not doc and isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant)
                    and isinstance(after.value.value, str)):
                doc = inspect.cleandoc(after.value.value)
            fields[name] = Param(name, default, doc)
    return fields


_SECTION_HEADER = re.compile(r"^[A-Z0-9 /&()_-]+$")


def _yaml_params(path: Path) -> tuple[str, list[Param]]:
    """The node key and its ros__parameters, each with the comment block above it.

    Only the flat `key: value` lines a parameters.yaml holds are read; a
    comment block separated from its key by a blank line is a section heading,
    and ALL-CAPS comment lines are headings too.
    """
    node_key, params, comment = "", [], []
    for raw in path.read_text().splitlines():
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        if not stripped:
            comment = []
        elif stripped.startswith("#"):
            text = stripped.lstrip("#").strip()
            if not _SECTION_HEADER.match(text) or not text:
                comment.append(text)
        elif indent == 0 and stripped.endswith(":"):
            node_key, comment = stripped[:-1], []
        elif stripped == "ros__parameters:":
            comment = []
        elif ":" in stripped and indent >= 4:
            key, _, value = stripped.partition(":")
            value = value.split(" #")[0].strip()
            # wrapped lines join; an empty comment line starts a new paragraph
            doc = "\n\n".join(p.strip() for p in " ".join(comment).split("  ") if p.strip())
            params.append(Param(key.strip(), value, doc))
            comment = []
    return node_key, params


def _launch_files(root: Path, executable: str) -> list[str]:
    out = []
    for f in sorted(list(root.glob("src/*/launch/*.py")) + list(root.glob("launch/*.py"))):
        text = f.read_text()
        if re.search(rf"""executable\s*=\s*['"]{re.escape(executable)}['"]""", text):
            out.append(str(f.relative_to(root)))
    return out


def discover(root: Path) -> list[RosNode]:
    nodes = []
    for setup_py in sorted(root.glob("src/*/setup.py")):
        pkg_dir = setup_py.parent
        for exe, module in _console_scripts(setup_py):
            mod_path = pkg_dir / (module.replace(".", "/") + ".py")
            if not mod_path.exists():
                continue
            source = mod_path.read_text()
            tree = ast.parse(source)
            cls = next((c for c in tree.body if isinstance(c, ast.ClassDef)
                        and any(ast.unparse(b).split(".")[-1] == "Node" for b in c.bases)), None)
            if cls is None:
                continue
            name = exe
            for call in ast.walk(cls):
                if (isinstance(call, ast.Call) and _callee(call) == "__init__" and call.args
                        and isinstance(call.args[0], ast.Constant)):
                    name = call.args[0].value
                    break
            node = RosNode(
                package=pkg_dir.name, executable=exe, name=name, cls=cls.name,
                module_path=str(mod_path.relative_to(root)), class_line=cls.lineno,
                module_doc=inspect.cleandoc(ast.get_docstring(tree, clean=False) or ""),
                class_doc=inspect.cleandoc(ast.get_docstring(cls, clean=False) or ""),
                topics=_topics(tree),
            )
            # parameters: the YAML file, then what the code declares, then the Config model
            config = _config_fields(tree)
            yaml_file = pkg_dir / "resource" / "parameters.yaml"
            params: dict[str, Param] = {}
            if yaml_file.exists():
                _, yaml_params = _yaml_params(yaml_file)
                node.params_file = str(yaml_file.relative_to(root))
                for p in yaml_params:
                    if not p.doc and p.name in config:
                        p.doc = config[p.name].doc
                    params[p.name] = p
            for p in _declared_params(tree, source):
                params.setdefault(p.name, p)
            for name_, p in config.items():
                if name_ not in params:
                    params[name_] = p
            node.params = list(params.values())
            if (pkg_dir / "README.md").exists():
                node.readme = str((pkg_dir / "README.md").relative_to(root))
            node.launch = _launch_files(root, exe)
            nodes.append(node)
    return nodes


@dataclass
class Message:
    name: str
    path: str
    doc: str
    fields: list[tuple[str, str, str]]     # type, name, comment


def messages(root: Path) -> list[Message]:
    out = []
    for f in sorted(root.glob("src/*/msg/*.msg")):
        doc, fields, in_header = [], [], True
        for line in f.read_text().splitlines():
            s = line.strip()
            if s.startswith("#"):
                if in_header:
                    doc.append(s.lstrip("#").strip())
                continue
            if not s:
                continue
            in_header = False
            body, _, comment = s.partition("#")
            parts = body.split()
            if len(parts) >= 2:
                fields.append((parts[0], parts[1], comment.strip()))
        out.append(Message(f.stem, str(f.relative_to(root)), " ".join(doc), fields))
    return out


# ---------------------------------------------------------------- writing


def _docstring_md(doc: str) -> str:
    """A docstring as Markdown: indented blocks become code blocks.

    Docstrings put an indented block right under its lead-in line ("Publishes:"
    then the topics); Markdown needs a blank line there, or it runs them into
    one paragraph.
    """
    lines, out = doc.splitlines(), []
    for i, line in enumerate(lines):
        indented = line.startswith("    ")
        prev = lines[i - 1] if i else ""
        if indented and prev.strip() and not prev.startswith("    "):
            out.append("")
        if not indented and line.strip() and prev.startswith("    "):
            out.append("")
        out.append(line)
    return "\n".join(out)


def _escape(text: str) -> str:
    """Prose for a table cell."""
    return text.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _code(text: str) -> str:
    """A code span for a table cell."""
    return "`" + text.replace("|", "\\|") + "`"


def _msg_link(msg: str, known: set[str], prefix: str) -> str:
    if msg in known:
        return f"[`{msg}`]({prefix}messages.md#{msg.lower()})"
    return f"`{msg}`"


def node_page(node: RosNode, others: list[RosNode], known_msgs: set[str], blob: str) -> str:
    md = [f"# {node.executable}", ""]
    meta = [f"package `{node.package}`", f"node name `{node.name}`",
            f"[`{node.module_path}`]({blob}{node.module_path}#L{node.class_line})"]
    md += [" · ".join(meta), "", "```bash", f"ros2 run {node.package} {node.executable}", "```", ""]
    if node.module_doc:
        md += [_docstring_md(node.module_doc), ""]
    if node.class_doc:
        md += [f"## `{node.cls}`", "", _docstring_md(node.class_doc), ""]

    md += ["## Topics", ""]
    for direction, title in (("sub", "Subscribes to"), ("pub", "Publishes")):
        rows = [t for t in node.topics if t.direction == direction]
        if not rows:
            continue
        other_dir = "pub" if direction == "sub" else "sub"
        md += [f"**{title}**", "", "| Topic | Type | " + ("From" if direction == "sub" else "To") + " |",
               "|---|---|---|"]
        for t in rows:
            peers = [o for o in others if o is not node
                     and any(ot.name == t.name and ot.direction == other_dir for ot in o.topics)]
            peer = ", ".join(f"[{o.executable}]({o.slug}.md)" for o in peers) or "–"
            cond = " *(conditional)*" if t.conditional else ""
            md.append(f"| {_code(t.name)}{cond} | {_msg_link(t.msg, known_msgs, '')} | {peer} |")
        md.append("")
    if any(t.conditional for t in node.topics):
        md += ["*Conditional*: created only on some paths (a parameter, the sensor profile); "
               "see the docstring above.", ""]

    if node.params:
        md += ["## Parameters", ""]
        if node.params_file:
            md += [f"Defaults from [`{node.params_file}`]({blob}{node.params_file}).", ""]
        md += ["| Name | Default | Description |", "|---|---|---|"]
        for p in node.params:
            default = _code(p.default) if p.default else "*required*"
            doc = _escape(p.doc).replace("\n\n", "<br><br>").replace("\n", " ")
            md.append(f"| `{p.name}` | {default} | {doc} |")
        md.append("")

    more = [f"The implementation: [`{node.module}`]({api_uri(node.package, node.module, rel=True)}), "
            "with every method and its source."]
    if node.launch:
        more.append("Launched by " + ", ".join(f"[`{f}`]({blob}{f})" for f in node.launch) + ".")
    if node.readme:
        more.append(f"More about the package in its [README]({blob}{node.readme}).")
    if more:
        md += ["## See also", "", *more, ""]
    return "\n".join(md)


def _mermaid_id(text: str) -> str:
    return re.sub(r"\W", "_", text)


def overview_page(nodes: list[RosNode], msg_names: set[str]) -> str:
    md = ["# ROS system", "",
          "The ROS 2 nodes in `src/`, generated from the code at every build of this site: "
          "their docstrings, the topics they create and the parameters they read. "
          "Edit the code, not this page.", ""]

    # nodes and the topics between them (a topic someone publishes and someone else reads)
    pubs: dict[str, list[RosNode]] = {}
    subs: dict[str, list[RosNode]] = {}
    for n in nodes:
        for t in n.topics:
            (pubs if t.direction == "pub" else subs).setdefault(t.name, []).append(n)
    # one arrow per pair of nodes, labelled with every topic it carries
    edges: dict[tuple[str, str], list[str]] = {}
    for t in sorted(pubs):
        for p in pubs[t]:
            for s in subs.get(t, []):
                if p is not s:
                    edges.setdefault((p.executable, s.executable), []).append(t)
    md += ["```mermaid", "flowchart LR"]
    for n in nodes:
        md.append(f'    {_mermaid_id(n.executable)}["{n.executable}"]')
    for (a, b), topics in edges.items():
        label = "<br/>".join(topics)
        md.append(f'    {_mermaid_id(a)} -- "{label}" --> {_mermaid_id(b)}')
    md += ["```", ""]
    md += ["Each arrow is the topics one node publishes and the other subscribes to. "
           "Not all of them run together: "
           "`mujoco_sim_node` (MuJoCo) and `protocol_bridge_node` "
           "(a protocol simulator such as Unity) "
           "are alternatives, as are `route_planner_node` (plans and steers) and "
           "`graph_route_planner_node` with `route_follower_node`. Topics only one side of "
           "the stack touches are in the tables below.", ""]

    md += ["## Nodes", "", "| Node | Package | What it does |", "|---|---|---|"]
    for n in nodes:
        md.append(f"| [{n.executable}]({n.slug}.md) | `{n.package}` | {_escape(n.summary)} |")
    md.append("")

    md += ["## Topics", "", "| Topic | Type | Published by | Subscribed by |", "|---|---|---|---|"]
    types = {}
    for n in nodes:
        for t in n.topics:
            types.setdefault(t.name, t.msg)
    for t in sorted(types):
        p = ", ".join(f"[{n.executable}]({n.slug}.md)" for n in pubs.get(t, [])) or "–"
        s = ", ".join(f"[{n.executable}]({n.slug}.md)" for n in subs.get(t, [])) or "–"
        md.append(f"| {_code(t)} | {_msg_link(types[t], msg_names, '')} | {p} | {s} |")
    md.append("")
    md += ["Message types of the stack's own package are on [Messages](messages.md).", ""]
    return "\n".join(md)


def messages_page(msgs: list[Message], blob: str) -> str:
    md = ["# Messages", "", "The stack's own message types (`boat_msgs`), from their `.msg` files.", ""]
    for m in msgs:
        md += [f"## {m.name}", ""]
        if m.doc:
            md += [_escape(m.doc), ""]
        md += [f"[`{m.path}`]({blob}{m.path})", "", "| Field | Type | Description |", "|---|---|---|"]
        for typ, name, comment in m.fields:
            link = f"[`{typ}`](#{typ.rstrip('[]').lower()})" if typ.rstrip("[]") in {x.name for x in msgs} else f"`{typ}`"
            md.append(f"| `{name}` | {link} | {_escape(comment)} |")
        md.append("")
    return "\n".join(md)


# ---------------------------------------------------------------- API reference


def python_packages(root: Path) -> dict[str, list[str]]:
    """Package -> its modules (dotted, without __init__), for each Python package in src/."""
    out = {}
    for pkg_dir in sorted(root.glob("src/*/*/__init__.py")):
        pkg = pkg_dir.parent
        if pkg.name != pkg.parent.name:        # src/<name>/<name>/: the package itself
            continue
        modules = []
        for f in sorted(pkg.rglob("*.py")):
            rel = f.relative_to(pkg.parent).with_suffix("")
            if "__pycache__" in rel.parts or rel.name == "__init__" or rel.name.startswith("_"):
                continue
            modules.append(".".join(rel.parts))
        out[pkg.name] = modules
    return out


def api_uri(package: str, module: str, rel: bool = False) -> str:
    """Site path of a module's API page; rel: relative to a page in SECTION/."""
    path = f"api/{package}/{module.removeprefix(package + '.').replace('.', '/')}.md"
    return path if rel else f"{SECTION}/{path}"


def api_page(module: str, root: Path) -> str:
    # The module docstring is the page's introduction; without one, the page
    # starts with the members. (No show_docstring_description: false for that:
    # options apply to the members too, and would hide every class's and
    # function's description on the page.)
    return "\n".join([
        f"# `{module}`", "",
        f"::: {module}",
        "    options:",
        f"      show_root_heading: false",
        f"      show_root_toc_entry: false",
        "",
    ])


def package_page(package: str, modules: list[str], root: Path) -> str:
    """A package's page: its __init__ docstring, then its modules with their one-line summaries.

    It is the package's section index in the nav (theme feature navigation.indexes), so clicking
    the package opens it.
    """
    md = [f"# `{package}`", "",
          f"::: {package}",
          "    options:",
          "      show_root_heading: false",
          "      show_root_toc_entry: false",
          "      members: false",
          "",
          "## Modules", ""]
    for m in modules:
        source = root / "src" / package / (m.replace(".", "/") + ".py")
        doc = ast.get_docstring(ast.parse(source.read_text())) or ""
        summary = doc.strip().split("\n\n")[0].replace("\n", " ")
        link = api_uri(package, m).removeprefix(f"{SECTION}/api/{package}/")
        md.append(f"- [`{m}`]({link})" + (f": {summary}" if summary else ""))
    return "\n".join(md) + "\n"


def api_pages(root: Path) -> tuple[dict[str, str], dict[str, list]]:
    """Module pages and a page per package, and per package its nav entries (package page first)."""
    out, nav = {}, {}
    for pkg, modules in python_packages(root).items():
        index = f"{SECTION}/api/{pkg}/index.md"
        out[index] = package_page(pkg, modules, root)
        nav[pkg] = [index]
        for m in modules:
            uri = api_uri(pkg, m)
            out[uri] = api_page(m, root)
            nav[pkg].append({m: uri})
    return out, nav


def pages(root: Path, repo_url: str) -> tuple[dict[str, str], list, dict[str, list]]:
    """The generated pages (site path -> Markdown), the ROS system nav, and the nav entries of
    the API reference of the packages that are not ROS (NON_ROS), per nav section."""
    blob = repo_url.rstrip("/") + "/blob/main/"
    nodes = discover(root)
    msgs = messages(root)
    known = {m.name for m in msgs}
    out = {f"{SECTION}/index.md": overview_page(nodes, known)}
    for n in nodes:
        out[f"{SECTION}/{n.slug}.md"] = node_page(n, nodes, known, blob)
    out[f"{SECTION}/messages.md"] = messages_page(msgs, blob)
    api, api_nav = api_pages(root)
    out.update(api)
    nav = [{"Overview": f"{SECTION}/index.md"},
           {"Nodes": [{n.executable: f"{SECTION}/{n.slug}.md"} for n in nodes]},
           {"Messages": f"{SECTION}/messages.md"},
           {"API reference": [{pkg: entries} for pkg, entries in api_nav.items() if pkg not in NON_ROS]}]
    other: dict[str, list] = {}
    for pkg, entries in api_nav.items():
        if pkg in NON_ROS:
            section, title = NON_ROS[pkg]
            other.setdefault(section, []).append({title: entries})
    return out, nav, other


if __name__ == "__main__":       # preview: python .github/docs/ros_system.py [page]
    import sys
    root = Path(__file__).resolve().parents[2]
    generated, _, _ = pages(root, "https://github.com/CptK/sailboat-simulator")
    if len(sys.argv) > 1:
        print(generated[sys.argv[1]])
    else:
        print("\n".join(generated))
