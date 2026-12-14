#!/usr/bin/env python3
"""Export a simulator's own maps (Unity's "sprint", "archipelago") as map files for the stack.

    python3 scripts/scenarios/export_unity_maps.py         # both, from ws://127.0.0.1:8765
    python3 scripts/scenarios/export_unity_maps.py sprint --url ws://host:8765

Each map is loaded through the simulator protocol; its `loaded.land` grid (land
and water shallower than its `depth`) becomes maps/unity_<name>.geojson, in the
simulator's metres, and catalog.yaml gets an entry under the same name. A
scenario with ``map: sprint`` then means the same water to Unity, to the
planner and route follower (map_path), and to scenario checks.

Unity's islands are generated from code, so the files only change when the
game's maps do: run this again then, and commit the result.

Needs the simulator running (docs/unity.md) and `pip install -e src/sim_protocol`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "sim_protocol"))

from sim_protocol import SimClient  # noqa: E402
from sim_protocol.land import to_geojson  # noqa: E402

MAPS_DIR = REPO / "maps"
CATALOG = MAPS_DIR / "catalog.yaml"
BEGIN = "# --- exported from the Unity simulator (scripts/scenarios/export_unity_maps.py) ---"
END = "# --- end of exported maps ---"


def catalog_block(entries: dict[str, str]) -> str:
    lines = [BEGIN]
    for name, description in sorted(entries.items()):
        lines += ["", f"{name}:", f"  file: unity_{name}.geojson", f"  description: {description}"]
    lines += ["", END]
    return "\n".join(lines) + "\n"


def update_catalog(entries: dict[str, str]) -> None:
    """Replace the exported block of catalog.yaml (keeping entries exported before that are not redone)."""
    text = CATALOG.read_text()
    old: dict[str, str] = {}
    if BEGIN in text:
        head, rest = text.split(BEGIN, 1)
        block, tail = rest.split(END, 1)
        name = None
        for line in block.splitlines():
            if line and not line.startswith(" ") and line.endswith(":"):
                name = line[:-1]
            elif name and line.strip().startswith("description:"):
                old[name] = line.split(":", 1)[1].strip()
        text = head.rstrip("\n") + "\n\n" + "{BLOCK}" + tail.lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n\n{BLOCK}"
    old.update(entries)
    CATALOG.write_text(text.replace("{BLOCK}", catalog_block(old)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", nargs="*", default=["sprint", "archipelago"])
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    args = parser.parse_args()

    entries = {}
    with SimClient(args.url) as sim:
        for name in args.maps:
            loaded = sim.load(name)
            if loaded.land is None:
                print(f"{name}: the simulator sent no land grid", file=sys.stderr)
                return 1
            grid = loaded.land
            data = to_geojson(grid, name)
            data["properties"]["simulator"] = f"{sim.hello.simulator} {sim.hello.simulator_version}"
            path = MAPS_DIR / f"unity_{name}.geojson"
            path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
            width, height = grid.cols * grid.cell, grid.rows * grid.cell
            entries[name] = (f"Unity's {name} map, {width:.0f} x {height:.0f} m round its course "
                             f"(land and water under {grid.depth:g} m deep)")
            print(f"{name}: {len(data['features']) - 1} land areas -> {path.relative_to(REPO)}")
    update_catalog(entries)
    print(f"catalog: {', '.join(entries)} in {CATALOG.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
