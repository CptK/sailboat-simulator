"""Check a Landgraben run against the island task: winding angle around the island,
which side was reached first, closest approach to red/blue/green, and the yellow gate.

    python3 scripts/bots/check_island_task.py runs/<run>
"""
import csv
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "graph_route_planner"))
sys.path.insert(0, str(REPO / "scripts" / "scenarios"))
from graph_route_planner.map_loader import load_map  # noqa: E402
from scenario import load_scenario  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

run = Path(sys.argv[1])
sc = load_scenario(str(run / "scenario.yaml")) if (run / "scenario.yaml").is_file() else load_scenario("landgraben")
buoy = {}
for b in sc.buoys:
    buoy.setdefault(b.color, []).append((b.east, b.north))
m = load_map("landgraben")
island = max((f.polygon for f in m.features if not f.is_water), key=lambda p: p.area)
cx, cy = island.centroid.x, island.centroid.y

rows = [(float(r["t"]), float(r["east"]), float(r["north"]), r["colliding"] == "True")
        for r in csv.DictReader(open(run / "trace.csv"))]
summary = json.loads((run / "run.json").read_text())["summary"]

# 1. Winding around the island centre (+ = counter-clockwise).
wind = 0.0
prev = math.atan2(rows[0][2] - cy, rows[0][1] - cx)
for t, x, y, _ in rows[1:]:
    a = math.atan2(y - cy, x - cx)
    d = (a - prev + math.pi) % (2 * math.pi) - math.pi
    wind += d
    prev = a
print(f"run: {run.name}")
print(f"  sim {summary['sim_time']} s, {summary['decisions']} decisions, end: {summary['end_reason']}, "
      f"aground {summary['time_aground']} s ({summary['groundings']}x)")
print(f"  around the island: {math.degrees(wind):+.0f} deg "
      f"({'counter-clockwise' if wind > 0 else 'clockwise'}; full lap = 360)")


# 2./3. Closest approach to each mark, and when.
def closest(p):
    best = min(rows, key=lambda r: math.dist((r[1], r[2]), p))
    return math.dist((best[1], best[2]), p), best[0]


# Red side first: did the boat get east of the island (x > island max x - 10) before west?
east_t = next((t for t, x, y, _ in rows if x > island.bounds[2] - 5 and y > island.bounds[1]), None)
west_t = next((t for t, x, y, _ in rows if x < island.bounds[0] + 5 and y > island.bounds[1]), None)
print(f"  first reached the east (red) side at t={east_t}, the west side at t={west_t}")
for color in ("red", "blue", "green"):
    d, t = closest(buoy[color][0])
    print(f"  closest to {color:5}: {d:5.1f} m at t={t:6.1f} s")

# 4. Yellow gate.
y1, y2 = buoy["yellow"]
gate = LineString([y1, y2])
crossings = []
for (t0, x0, yy0, _), (t1, x1, yy1, _) in zip(rows, rows[1:]):
    if LineString([(x0, yy0), (x1, yy1)]).intersects(gate):
        crossings.append(t1)
_, ex, ey, _ = rows[-1]
mid = ((y1[0] + y2[0]) / 2, (y1[1] + y2[1]) / 2)
print(f"  crossed the yellow gate at t = {[round(c, 1) for c in crossings]}")
print(f"  final position ({ex:.1f}, {ey:.1f}), {math.dist((ex, ey), mid):.1f} m from the gate's middle; "
      f"{Point(ex, ey).distance(gate):.1f} m from the gate line")
