"""Build the MuJoCo model of an environment: the boat's XML plus buoys, land and overlays.

build_env takes resource/sailboat.xml and adds, as XML:

- buoys: an orange (or coloured) cylinder with a flag, per buoy;
- the course line and route segments: mocap bodies that SailboatSimulation moves at runtime,
  hidden from the onboard camera (OVERLAY_GEOM_GROUP);
- land: each polygon extruded into a low grassy bank (visual only), plus an invisible convex
  prism per triangle for collisions, since MuJoCo collides a mesh as its convex hull;
- a larger water plane, when the map needs one, with the water texture kept at its usual scale.

SailboatSimulation compiles the result, so a new environment is a new model.

## Maps

load_map_world loads a map as the graph planner does and makes a world for it: a square centred
on the origin that holds the map's water plus a margin (at least 400 m across). Land is everything
in that square that is not water, so the shore around a lake, islands and the area beyond a
cropped coastline all stop the boat.

```python
from simulation.build_env import load_map_world
from simulation.sailboat_simulation import SailboatSimulation

name, water, half_size, land = load_map_world("landgraben")
sim = SailboatSimulation(obstacles=land, world_half_size=half_size)
```

Positions are metres east and north of the map's origin, as everywhere in the stack.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry


def get_buoy(x: float, y: float, r: float = 1.0, g: float = 0.5, b: float = 0.0) -> str:
    """The XML body of a buoy: a cylinder with a ball, a pole and a flag in its colour.

    Args:
        x: East coordinate in meters.
        y: North coordinate in meters.
        r: Red component [0.0, 1.0] (default: 1.0).
        g: Green component [0.0, 1.0] (default: 0.5 for orange).
        b: Blue component [0.0, 1.0] (default: 0.0).

    Returns:
        XML string for the buoy body.
    """
    ts = datetime.now().timestamp()
    rgba = f"{r} {g} {b} 1"
    return f'''
    <body name="mark_turn_{ts}" pos="{x} {y} 0">
      <geom name="mark_turn_body_{ts}" type="cylinder" size="0.5 0.8" pos="0 0 0.4"
            rgba="{rgba}"/>
      <geom name="mark_turn_top_{ts}" type="sphere" size="0.4" pos="0 0 1.3" rgba="{rgba}"/>
      <geom name="mark_turn_pole_{ts}" type="cylinder" size="0.05 1.0" pos="0 0 2.0"
            rgba="1 1 1 1"/>
      <geom name="mark_turn_flag_{ts}" type="box" size="0.5 0.02 0.3" pos="0.4 0 2.8"
            rgba="{rgba}"/>
    </body>
    '''


OVERLAY_GEOM_GROUP = 2
"""Geom group for debug overlays (route, course line, wind arrow).

MuJoCo's viewer shows groups 0-2 by default, so overlays stay visible there; the onboard camera
switches this group off so a policy never sees them.
"""

MAX_ROUTE_SEGMENTS = 20
"""How many route segments can be drawn; a longer route is cut off."""


def get_route_segment_mocap(index: int) -> str:
    """The XML of a mocap body for one route segment, hidden until positioned at runtime.

    Args:
        index: Segment index for unique naming.

    Returns:
        XML string for the route segment mocap body.
    """
    # Start hidden underground; will be positioned at runtime
    return f'''
    <body name="route_segment_{index}" mocap="true" pos="0 0 -100">
      <geom name="route_segment_geom_{index}" type="box"
            size="1 0.08 0.015"
            rgba="1 0.5 0 0.7"
            contype="0" conaffinity="0" group="{OVERLAY_GEOM_GROUP}"/>
    </body>
    '''


def get_course_line_mocap(length: float = 20.0) -> str:
    """The XML of a mocap body for the course line, positioned at runtime.

    Args:
        length: Length of the line in meters.

    Returns:
        XML string for the course line mocap body.
    """
    half_length = length / 2

    return f'''
    <body name="course_line" mocap="true" pos="0 0 0.01">
      <geom name="course_line_geom" type="box"
            size="{half_length:.1f} 0.1 0.02"
            rgba="0 1 0 0.5"
            contype="0" conaffinity="0" group="{OVERLAY_GEOM_GROUP}"/>
    </body>
    '''


WORLD_HALF_SIZE = 200.0
"""Half the side length of the water plane in sailboat.xml (size="200 200 1"), in metres.

Also the smallest world built. Larger maps get a larger world (see world_half_size_for); land is
drawn everywhere in it that is not water.
"""

WORLD_MAP_MARGIN = 50.0
"""Land kept around a map beyond its furthest edge, in metres, so the world does not visibly end
at the map's border."""

WATER_TILE_M = 8.0
"""Size of one repeat of the water texture, in metres.

Kept constant when the world grows, so the water looks the same: the tiles are what make speed
and turning visible in the onboard camera.
"""


def world_half_size_for(water: BaseGeometry) -> float:
    """Half the side of a square world centred on the origin that holds `water`.

    Args:
        water: The map's navigable water (any shapely geometry).

    Returns:
        Metres: the water's furthest reach plus WORLD_MAP_MARGIN, rounded up, and at least
        WORLD_HALF_SIZE (also for empty water).
    """
    if water.is_empty:
        return WORLD_HALF_SIZE
    x0, y0, x1, y1 = water.bounds
    reach = max(abs(x0), abs(y0), abs(x1), abs(y1))
    return max(WORLD_HALF_SIZE, math.ceil(reach + WORLD_MAP_MARGIN))


def land_from_water(water: BaseGeometry, half_size: float) -> list[Polygon]:
    """Land polygons for a map: everything in the world that is not water.

    That is the shore around a pond, islands, the area beyond a cropped
    coastline map — everything the boat must not sail into.

    Args:
        water: The map's navigable water.
        half_size: Half the world's side, from world_half_size_for.

    Returns:
        A list of shapely Polygons.
    """
    from shapely.geometry import box

    land = box(-half_size, -half_size, half_size, half_size).difference(water)
    if land.is_empty:
        return []
    return list(land.geoms) if land.geom_type == "MultiPolygon" else [land]


def load_map_world(map_path: str) -> tuple[str, BaseGeometry, float, list[Polygon]]:
    """Load a map and size the simulated world around it.

    The simulation node and the offline renderer both build their world with
    this, so a recording renders with exactly the land it was sailed on.

    Args:
        map_path: A name from maps/catalog.yaml, a KML file in maps/, or a path
            (resolved like the graph planner does, crop and scale included).

    Returns:
        (name, water, half_size, land): the map's name, its navigable water,
        half the world's side, and the land polygons (see land_from_water).
    """
    from graph_route_planner.map_loader import load_map

    sail_map = load_map(map_path)
    half_size = world_half_size_for(sail_map.water)
    return sail_map.name, sail_map.water, half_size, land_from_water(sail_map.water, half_size)


OBSTACLE_BOTTOM = -0.1
"""Height of the visible land's underside, in metres: the water plane.

Land is a low grassy bank rising from the water. It is tall enough that the onboard camera, about
1.35 m above the water, sees the shoreline as a band along the horizon rather than a hairline,
and low enough not to hide buoys behind it from the chase camera.
"""
OBSTACLE_TOP = 0.5
"""Height of the visible land's top, in metres."""
OBSTACLE_RGBA = "0.35 0.55 0.25 1"
"""The land's colour, as MuJoCo rgba."""


def _triangulate(polygon: Polygon) -> list[Polygon]:
    """Triangulate a polygon's face, respecting its edges and holes.

    A constrained Delaunay triangulation: every polygon edge is an edge of the
    result, so no triangle reaches past a coastline into the water. (An
    unconstrained Delaunay filtered by triangle centroid looks similar, but on
    real coastlines some triangles straddle the shore — invisible rocks in open
    water once they are turned into collision prisms.)

    Args:
        polygon: A shapely Polygon.

    Returns:
        A list of shapely Polygon triangles covering the face exactly.
    """
    import shapely

    return list(shapely.constrained_delaunay_triangles(polygon).geoms)


def get_obstacle_mesh(index: int, polygon: Polygon, bottom: float = OBSTACLE_BOTTOM,
                      top: float = OBSTACLE_TOP) -> tuple[str, str]:
    """Extrude a map polygon into a thin MuJoCo mesh asset plus its geom.

    The mesh is a closed prism: the triangulated face at `top`, the same face
    reversed at `bottom`, and a wall quad for every edge of every ring. Winding
    is made consistent by orienting the polygon first — exterior
    counter-clockwise, holes clockwise — so the faces survive backface culling.

    Args:
        index: Unique index, used to name the mesh and geom.
        polygon: A shapely Polygon in local (east, north) metres.
        bottom: Underside height in metres.
        top: Upper surface height in metres.

    Returns:
        `(asset_xml, geom_xml)` — the mesh belongs in <asset>, the geom in
        <worldbody>.
    """
    from shapely.geometry.polygon import orient

    polygon = orient(polygon, sign=1.0)

    verts: list[tuple[float, float, float]] = []
    seen: dict[tuple[float, float, float], int] = {}

    def vid(x: float, y: float, z: float) -> int:
        key = (round(x, 4), round(y, 4), round(z, 4))
        if key not in seen:
            seen[key] = len(verts)
            verts.append(key)
        return seen[key]

    faces: list[tuple[int, int, int]] = []

    for tri in _triangulate(polygon):
        a, b, c = list(tri.exterior.coords)[:3]
        # Delaunay output has arbitrary winding; force counter-clockwise seen
        # from above so the top face points up and the bottom face points down.
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
            b, c = c, b
        faces.append((vid(*a, top), vid(*b, top), vid(*c, top)))
        faces.append((vid(*c, bottom), vid(*b, bottom), vid(*a, bottom)))

    for ring in [polygon.exterior, *polygon.interiors]:
        pts = list(ring.coords)
        for p, q in zip(pts, pts[1:]):
            lo_p, lo_q = vid(*p, bottom), vid(*q, bottom)
            hi_q, hi_p = vid(*q, top), vid(*p, top)
            faces.append((lo_p, lo_q, hi_q))
            faces.append((lo_p, hi_q, hi_p))

    vertex_attr = " ".join(f"{x} {y} {z}" for x, y, z in verts)
    face_attr = " ".join(f"{a} {b} {c}" for a, b, c in faces)

    asset = f'<mesh name="obstacle_mesh_{index}" vertex="{vertex_attr}" face="{face_attr}"/>'
    # Visual only: contype/conaffinity 0. Collision is handled by separate
    # convex prisms (get_land_collision), since MuJoCo would collide this
    # non-convex mesh as its convex hull.
    geom = (f'<geom name="obstacle_{index}" type="mesh" mesh="obstacle_mesh_{index}" '
            f'rgba="{OBSTACLE_RGBA}" contype="0" conaffinity="0"/>')
    return asset, geom


COLLISION_BOTTOM = -5.0
"""Height of the land colliders' underside, in metres.

MuJoCo collides a mesh as its convex hull, so the visible land mesh cannot be used: the hull of
"the world minus a pond" covers the pond too. Instead every triangle of the land gets its own
invisible convex prism. They are far taller than the visible bank so the boat's collider, which
sits at water level, always meets their side walls and never their top face: a vertical contact
normal acts on none of the boat's planar degrees of freedom (x, y, yaw) and would let it slide
straight through.
"""
COLLISION_TOP = 5.0
"""Height of the land colliders' top, in metres."""

LAND_COLLISION_BIT = 2
"""contype/conaffinity bit for boat-vs-land contacts.

The boat collider has it as contype, land as conaffinity, and nothing else uses it, so the boat
collides with land only (buoys keep MuJoCo's default bit 1 and are not touched).
"""

COLLIDER_GEOM_GROUP = 3
"""Geom group for invisible colliders; group 3 is hidden in MuJoCo's viewer and in every renderer
here by default."""

MIN_COLLISION_TRIANGLE_AREA = 1e-3
"""Triangles smaller than this (m²) are skipped: they cannot stop a boat, and a degenerate sliver
can make MuJoCo's convex-hull computation fail."""


def get_land_collision(index: int, polygon: Polygon) -> tuple[list[str], list[str]]:
    """Invisible convex collision prisms covering a land polygon.

    Args:
        index: Index of the polygon, used to name the meshes and geoms.
        polygon: A shapely Polygon of land in local (east, north) metres.

    Returns:
        `(asset_xmls, geom_xmls)` — one mesh asset and one geom per triangle.
    """
    assets, geoms = [], []
    for k, tri in enumerate(_triangulate(polygon)):
        if tri.area < MIN_COLLISION_TRIANGLE_AREA:
            continue
        corners = list(tri.exterior.coords)[:3]
        # Vertices only: MuJoCo builds the (convex) hull itself.
        vertex_attr = " ".join(f"{x:.4f} {y:.4f} {z}"
                               for z in (COLLISION_BOTTOM, COLLISION_TOP)
                               for x, y in corners)
        name = f"land_collision_{index}_{k}"
        assets.append(f'<mesh name="{name}_mesh" vertex="{vertex_attr}"/>')
        geoms.append(f'<geom name="{name}" type="mesh" mesh="{name}_mesh" '
                     f'contype="0" conaffinity="{LAND_COLLISION_BIT}" '
                     f'group="{COLLIDER_GEOM_GROUP}" rgba="0 0 0 0"/>')
    return assets, geoms


def build_env(
    path: str,
    buoys: list[tuple[float, float] | tuple[float, float, float, float, float]],
    include_course_line: bool = False,
    obstacles: list[Polygon] = [],
    world_half_size: float | None = None,
) -> str:
    """The boat's model XML with an environment added: buoys, overlays, land and world size.

    Args:
        path: Path to the base sailboat XML file.
        buoys: List of buoy definitions. Each can be:
            - (x, y) tuple for default orange color
            - (x, y, r, g, b) tuple for custom RGB color
        include_course_line: If True, adds a mocap body for the course line.
        obstacles: Shapely Polygons of land, in local (east, north) metres, drawn
            as low banks on the water. The boat collides with them (see
            get_land_collision), so it cannot sail through land.
        world_half_size: Half the side of the water plane, in metres. None keeps
            the model's own (WORLD_HALF_SIZE); larger maps need more.

    Returns:
        The model as an XML string, for mujoco.MjModel.from_xml_string.

    Raises:
        ValueError: The XML lacks the worldbody, the water plane or the asset section.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("No worldbody found in XML.")

    if world_half_size is not None:
        water = worldbody.find("geom[@name='water']")
        if water is None:
            raise ValueError("No water plane found in XML.")
        water.set("size", f"{world_half_size} {world_half_size} 1")
        material = root.find("asset/material[@name='water_mat']")
        if material is not None:
            repeat = 2 * world_half_size / WATER_TILE_M   # 50 for the default 400 m
            material.set("texrepeat", f"{repeat:g} {repeat:g}")

    # Add buoys
    for buoy in buoys:
        if len(buoy) == 2:
            buoy_xml = get_buoy(buoy[0], buoy[1])
        else:
            buoy_xml = get_buoy(buoy[0], buoy[1], buoy[2], buoy[3], buoy[4])
        buoy_element = ET.fromstring(buoy_xml)
        worldbody.append(buoy_element)

    # Add course line mocap body (position updated at runtime)
    if include_course_line:
        course_xml = get_course_line_mocap()
        course_element = ET.fromstring(course_xml)
        worldbody.append(course_element)

        # Add route segment mocap bodies (positioned at runtime)
        for i in range(MAX_ROUTE_SEGMENTS):
            segment_xml = get_route_segment_mocap(i)
            segment_element = ET.fromstring(segment_xml)
            worldbody.append(segment_element)

    # Add obstacles as thin extruded meshes. The mesh data goes in <asset> and
    # the geom in <worldbody>, so both are needed even for one obstacle.
    if obstacles:
        asset = root.find("asset")
        if asset is None:
            raise ValueError("No asset section found in XML.")
        for index, polygon in enumerate(obstacles):
            if polygon.is_empty:
                continue
            asset_xml, geom_xml = get_obstacle_mesh(index, polygon)
            asset.append(ET.fromstring(asset_xml))
            worldbody.append(ET.fromstring(geom_xml))
            col_assets, col_geoms = get_land_collision(index, polygon)
            for col_asset in col_assets:
                asset.append(ET.fromstring(col_asset))
            for col_geom in col_geoms:
                worldbody.append(ET.fromstring(col_geom))

    return ET.tostring(root, encoding="unicode")
