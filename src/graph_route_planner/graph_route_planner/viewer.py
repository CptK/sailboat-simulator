"""Interactive route planner: click a start and a goal, tune the planner with sliders.

A development tool for the planner itself: it shows the route, the navigable area and, if wanted,
the whole search graph, and replans whenever a setting changes, so the effect of each one is
visible at once. The ROS node does not need it.

```sh
python -m graph_route_planner.viewer                     # maps/Test.kml (DEFAULT_MAP)
python -m graph_route_planner.viewer kornaten --wind 45  # a catalog name, a file in maps/, a path
ros2 run graph_route_planner graph_route_planner_viewer landgraben
```

Named maps come with their crop and scale from maps/catalog.yaml, exactly as the simulation and the
planner node use them. Every slider also has a command-line option (`--wind`, `--margin`,
`--grid`, `--merge`, `--min-leg`, `--max-leg`) for its starting value; see `--help`.

## Using it

- **Click** the water to set the start, click again for the goal; the route is planned between
  them. A third click starts a new pair. Clicks on land are refused.
- **wind**: the bearing the wind blows from (0-360°). Changes only the costs, so replanning is
  quick: the graph is reused.
- **margin**: the clearance from land, in metres (the dashed outline is the navigable area).
- **grid**: spacing of the open-water tacking points; finer finds better routes, but the graph
  grows with the square of the node count.
- **merge**: nodes closer than this are merged into one.
- **min leg** / **max leg**: the shortest and longest leg the graph offers.
- **show graph**: draws every edge of the search graph.
- **Clear**: forgets start and goal.
- The toolbar's zoom and pan work as usual; clicks are not taken as points while one is active.

Sliders take effect when the mouse is released, not while dragging. Changing anything but the
wind rebuilds the graph.

## Speed

Planning runs in the window's own thread, so the window does not respond until a plan is done:
instant on a pond-sized map, several seconds on an archipelago such as `kornaten` (the title then
says "Planning…" first). Larger maps (over LARGE_MAP_SPAN) therefore start with a coarser grid
and a leg limit. Drawing a fine graph also takes time, so "show graph" is best left off while
tuning.

Built on matplotlib's own widgets so there is no extra dependency, and so the drawing code is
shared with the static plots in `plotting.py`.
"""

import argparse
import logging
import math
import time

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, Slider

from matplotlib.backend_bases import Event
from shapely.geometry.base import BaseGeometry

from graph_route_planner import DEFAULT_MAP
from graph_route_planner.geometry import bbox_diagonal
from graph_route_planner.map_loader import SailMap, load_map
from graph_route_planner.planner import (
    CachedPlanner,
    Graph,
    NoWaterError,
    PlannerConfig,
    Position,
    Route,
)
from graph_route_planner.plotting import (
    LAND_COLOR,
    draw_navigable,
    draw_path,
    draw_water,
    draw_wind,
    plot_graph,
)
from graph_route_planner.sailing import SailingModel

log = logging.getLogger(__name__)

HEADER_BG = "#eceff1"
"""Background colour of the header bar with the sliders."""

VIEWER_DEFAULTS = PlannerConfig(margin=2.0, grid_spacing=6.0, merge_threshold=1.5)
"""Starting slider values: tuning suited to a pond-sized map.

The planner's own defaults assume a larger area (such as the tests' 170 x 150 m basin).
"""

LARGE_MAP_SPAN = 300.0
"""Maps wider than this (metres) get a coarser grid and a leg limit by default.

Otherwise their first plan takes minutes: the visibility graph grows with the square of its node
count.
"""
LARGE_MAP_MAX_LEG = 120.0
"""Default leg limit on large maps, in metres."""
LARGE_MAP_GRID_CELLS = 40
"""Default tacking grid on large maps: this many cells across the map."""


def search_defaults(sail_map: SailMap, grid: float | None,
                    max_leg: float | None) -> tuple[float, float | None]:
    """Grid spacing and leg limit to use when the command line leaves them out.

    Small maps keep the viewer's defaults (6 m grid, no leg limit). Larger ones
    get a grid of about LARGE_MAP_GRID_CELLS cells across and a leg limit, the
    same trade the archipelago scenarios make.

    Args:
        sail_map: The map to plan on.
        grid: The grid spacing given on the command line, or None.
        max_leg: The leg limit given on the command line, or None.

    Returns:
        ``(grid, max_leg)``: the given values, or the defaults for this map's size. A max_leg
        of None means no limit.
    """
    x0, y0, x1, y1 = sail_map.bounds
    span = max(x1 - x0, y1 - y0)
    large = span > LARGE_MAP_SPAN
    if grid is None:
        grid = (max(VIEWER_DEFAULTS.grid_spacing, round(span / LARGE_MAP_GRID_CELLS))
                if large else VIEWER_DEFAULTS.grid_spacing)
    if max_leg is None and large:
        max_leg = LARGE_MAP_MAX_LEG
    return grid, max_leg


class RoutePlannerViewer:
    """A click-to-plan window over one loaded map.

    Args:
        sail_map: The map to show.
        model: The boat's sailing model. Defaults to a northerly.
        config: Initial slider positions. Defaults to VIEWER_DEFAULTS.
    """

    # Map axes geometry, as a fraction of the figure.
    AX_X, AX_Y, AX_W, AX_H = 0.07, 0.05, 0.88, 0.79
    PAD = 0.04
    """Blank margin around the map, as a fraction of its span."""
    HEADROOM = 0.18
    """Extra space above the map for the wind arrows, as a fraction of its span."""

    def __init__(self, sail_map: SailMap, model: SailingModel | None = None,
                 config: PlannerConfig | None = None) -> None:
        self.map: SailMap = sail_map
        """The map shown and planned on."""
        self.model: SailingModel = model or SailingModel()
        """The sailing model; replaced whenever the wind slider moves."""
        self.config: PlannerConfig = config or VIEWER_DEFAULTS
        """The settings the sliders started from."""
        self.start: Position | None = None
        """The clicked start point, or None."""
        self.goal: Position | None = None
        """The clicked goal, or None."""

        # An empty path means "nothing to draw", mirroring Route: it keeps the
        # drawing code free of None checks.
        self.path: list[Position] = []
        """The last route's waypoints; empty if there is none."""
        self.graph: Graph = {}
        """The last plan's search graph, for the "show graph" overlay."""
        self.navigable: BaseGeometry | None = None
        """The last plan's navigable area (the water minus the margin), drawn dashed."""
        # The visibility graph only depends on the map and the search settings,
        # so it is kept between clicks and wind changes and rebuilt only when a
        # slider other than the wind moves. On a large map that is the
        # difference between seconds and minutes per click.
        self._planner: CachedPlanner | None = None
        self.status: str = "Click on water to set the start point."
        """The message in the title: what to do next, or the last route."""
        self.stats: str = ""
        """Graph size and planning time of the last plan, shown after the status."""

        # Set by slider callbacks, consumed on mouse release: sliders fire
        # continuously while dragging, and replanning per pixel would stall.
        self._dirty = False
        self._planning = False
        # How long the last plan took; a slow one gets a "Planning…" notice next time.
        self._last_plan_s = 0.0
        # The figure without the sliders, captured after every full draw, so that
        # moving a slider repaints only the sliders (see _blit_sliders).
        self._background: object | None = None

        x0, y0, x1, y1 = sail_map.bounds
        self.span: float = max(x1 - x0, y1 - y0)
        """The map's larger dimension, in metres; sizes the padding and the wind arrows."""

        # Match the window to the map's own aspect, or an equal-aspect plot
        # leaves half the width empty. Floored so the header row stays legible.
        self.view_w: float = (x1 - x0) + 2 * self.PAD * self.span
        """Width of the initial view, in metres, padding included."""
        self.view_h: float = (y1 - y0) + (self.PAD + self.HEADROOM) * self.span
        """Height of the initial view, in metres, padding and headroom included."""
        fig_h = 9.0
        fig_w = fig_h * (self.AX_H / self.AX_W) * (self.view_w / self.view_h)
        fig_w = min(max(fig_w, 9.0), 15.0)

        self.fig = plt.figure(figsize=(fig_w, fig_h))
        """The viewer's window."""
        manager = self.fig.canvas.manager
        if manager is not None:          # None under headless backends
            manager.set_window_title(
                f"Route planner — {sail_map.name} "
                f"({len(sail_map.features)} features, "
                f"{len(sail_map.components)} water body(ies), "
                f"{sail_map.water.area:.0f} m² navigable)"
            )

        self._build_header()

        # The map gets everything the header does not.
        self.ax = self.fig.add_axes((self.AX_X, self.AX_Y, self.AX_W, self.AX_H))
        """The map axes, below the header."""

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw_event)

        self.draw()

    # ── layout ────────────────────────────────────────────────────────────────

    def _build_header(self) -> None:
        """The toolbar across the top: six sliders, a toggle, a button."""
        bar = self.fig.add_axes((0.0, 0.87, 1.0, 0.13))
        bar.set_facecolor(HEADER_BG)
        bar.set_xticks([])
        bar.set_yticks([])
        for spine in bar.spines.values():
            spine.set_visible(False)
        bar.set_navigate(False)
        self.header = bar
        """The header bar's background axes."""

        # Six sliders do not fit on one line at the window's minimum width, so
        # the bar carries two rows. Everything still lives in the header.
        top_y, bot_y, row_h, w = 0.947, 0.902, 0.020, 0.105
        self.s_wind = Slider(self.fig.add_axes((0.055, top_y, w, row_h)),
                             "wind", 0.0, 360.0,
                             valinit=self.model.wind_bearing_deg, valstep=5.0,
                             valfmt="%.0f°")
        self.s_margin = Slider(self.fig.add_axes((0.275, top_y, w, row_h)),
                               "margin", 0.5, 10.0, valinit=self.config.margin, valstep=0.5)
        self.s_grid = Slider(self.fig.add_axes((0.495, top_y, w, row_h)),
                             "grid", 2.0, max(20.0, 2 * self.config.grid_spacing),
                             valinit=self.config.grid_spacing, valstep=0.5)

        self.s_merge = Slider(self.fig.add_axes((0.055, bot_y, w, row_h)),
                              "merge", 0.0, 5.0, valinit=self.config.merge_threshold, valstep=0.25)
        self.s_min_leg = Slider(self.fig.add_axes((0.275, bot_y, w, row_h)),
                                "min leg", 0.0, 20.0,
                                valinit=self.config.min_leg_distance, valstep=0.5)

        # The slider tops out at the map's own span, because a longer leg than
        # that cannot exist — so it opens at "no truncation", and dragging it
        # down is an explicit trade of accuracy for speed. Rounded up onto the
        # step grid, or valstep would snap below the span and clip legs again.
        step = 5.0
        span = math.ceil(bbox_diagonal(self.map.water) / step) * step
        init = self.config.max_leg_distance
        init = span if init is None else min(init, span)
        self.s_max_leg = Slider(self.fig.add_axes((0.495, bot_y, w, row_h)),
                                "max leg", step, span, valinit=init, valstep=step)

        # Wind rebuilds the model; the rest only retune the search.
        self.s_wind.on_changed(self._on_wind)
        self.sliders = (self.s_wind, self.s_margin, self.s_grid,
                        self.s_merge, self.s_min_leg, self.s_max_leg)
        """All six sliders, wind first."""
        for s in self.sliders[1:]:
            s.on_changed(self._mark_dirty)
        for s in self.sliders:
            s.label.set_fontsize(9)
            s.valtext.set_fontsize(9)
            # A slider normally redraws the whole figure at every step of a drag,
            # map, route and graph overlay included: up to a second per step on a
            # fine grid, which makes the slider lag far behind the mouse. Instead
            # the sliders are drawn on top of a saved image of the rest.
            s.drawon = False
            s.ax.set_animated(True)
            s.on_changed(self._blit_sliders)

        check_ax = self.fig.add_axes((0.685, 0.900, 0.115, 0.065))
        check_ax.set_facecolor(HEADER_BG)
        for spine in check_ax.spines.values():
            spine.set_visible(False)
        self.check = CheckButtons(check_ax, ["show graph"], [False])
        """The "show graph" toggle."""
        self.check.on_clicked(lambda _label: self.draw())

        self.btn_reset = Button(self.fig.add_axes((0.845, 0.915, 0.07, 0.035)), "Clear")
        """The Clear button: forgets start, goal and route."""
        self.btn_reset.on_clicked(self._on_reset)

    # ── state ─────────────────────────────────────────────────────────────────

    @property
    def show_graph(self) -> bool:
        """Whether "show graph" is ticked."""
        return self.check.get_status()[0]

    def _mark_dirty(self, _val: float) -> None:
        """A search slider moved: replan when the mouse is released."""
        self._dirty = True

    def _config_from_sliders(self) -> PlannerConfig:
        """Read the header sliders into a PlannerConfig.

        min leg is clamped below max leg: PlannerConfig rejects an empty range,
        and the sliders are independent, so a user can otherwise drag them past
        each other and crash the window.
        """
        max_leg = self.s_max_leg.val
        min_leg = min(self.s_min_leg.val, max_leg - 0.5)
        return PlannerConfig(
            margin=self.s_margin.val,
            grid_spacing=self.s_grid.val,
            merge_threshold=self.s_merge.val,
            max_leg_distance=max_leg,
            min_leg_distance=max(0.0, min_leg),
        )

    def _on_wind(self, bearing: float) -> None:
        """Rebuild the sailing model when the wind slider moves.

        Wind is a model parameter rather than a global, so turning the wind is
        just a new SailingModel; the no-go zone carries over.
        """
        self.model = SailingModel.from_bearing(bearing, no_go_deg=self.model.no_go_deg)
        self._dirty = True

    def _clear_route(self) -> None:
        """Drop the last plan, keeping start/goal alone."""
        self.path = []
        self.graph = {}
        self.navigable = None
        self.stats = ""

    def _on_reset(self, _event: Event) -> None:
        """The Clear button: forget start, goal and route."""
        self.start = None
        self.goal = None
        self._clear_route()
        self.status = "Click on water to set the start point."
        self.draw()

    def _navigating(self) -> bool:
        """True while the toolbar's pan/zoom is active, so clicks aren't points."""
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        return bool(getattr(toolbar, "mode", ""))

    def _on_click(self, event: Event) -> None:
        """A click on the map: set the start, or the goal and plan; ignored on land."""
        if self._planning or event.inaxes is not self.ax or self._navigating():
            return
        if event.xdata is None or event.ydata is None:
            return

        point = (float(event.xdata), float(event.ydata))
        if self.map.component_for(point) is None:
            self.status = "That is land — click on water."
            self.draw()
            return

        if self.start is None or self.goal is not None:
            # Starting a fresh pair.
            self.start, self.goal = point, None
            self._clear_route()
            self.status = "Now click the goal."
            self.draw()
        else:
            self.goal = point
            self.replan()

    def _on_release(self, _event: Event) -> None:
        """Mouse released: replan if a slider moved since the last plan."""
        if self._dirty and not self._planning:
            self._dirty = False
            self.replan()

    # ── slider drawing ────────────────────────────────────────────────────────

    def _on_draw_event(self, _event: Event) -> None:
        """After a full draw: save the image without the sliders, then draw them on it."""
        canvas = self.fig.canvas
        self._background = (canvas.copy_from_bbox(self.fig.bbox)
                            if canvas.supports_blit else None)
        self._draw_sliders()

    def _draw_sliders(self) -> None:
        """Draw the sliders, which the figure itself skips (they are animated)."""
        for s in self.sliders:
            self.fig.draw_artist(s.ax)

    def _blit_sliders(self, _val: float | None = None) -> None:
        """Repaint only the sliders: restore the saved image, draw them, show the result."""
        canvas = self.fig.canvas
        if self._background is None:        # no blitting backend, or not drawn yet
            canvas.draw_idle()
            return
        canvas.restore_region(self._background)
        self._draw_sliders()
        canvas.blit(self.fig.bbox)

    # ── planning ──────────────────────────────────────────────────────────────

    def replan(self) -> None:
        """Plan between start and goal with the current settings, and show the result.

        Does nothing but redraw until both points are set, and nothing at all while a plan is
        already running.
        """
        start, goal = self.start, self.goal
        if start is None or goal is None:
            self.draw()
            return
        # Re-entrancy guard. Planning runs on the UI thread, so any event
        # dispatched mid-plan must not start a second one on top of it.
        if self._planning:
            return

        self._planning = True
        try:
            if self._last_plan_s > 0.3:
                # Planning blocks the window; say so first, or a long plan looks
                # like a crash.
                self.ax.set_title("Planning…", fontsize=10)
                self.fig.canvas.draw()
                self.fig.canvas.flush_events()
            self._plan_now(start, goal)
        finally:
            self._planning = False

    def _plan_now(self, start: Position, goal: Position) -> None:
        """Plan, store the route, graph and stats, and redraw."""
        config = self._config_from_sliders()

        t0 = time.time()
        try:
            route = self._plan_route(start, goal, config)
        except NoWaterError as e:
            self._clear_route()
            self.status = f"No route: {e}"
            self.draw()
            return

        self.path = route.waypoints
        self.navigable = route.navigable
        self.graph = route.graph

        elapsed = time.time() - t0
        self._last_plan_s = elapsed
        if route.found:
            edges = sum(len(v) for v in route.graph.values()) // 2
            self.status = (f"Route: {len(route.waypoints)} waypoints, "
                           f"{route.duration:.2f} time units")
            self.stats = f"{len(route.graph)} nodes · {edges} edges · planned in {elapsed:.2f}s"
        else:
            self.status = "No route found — try a smaller margin."
            self.stats = f"{len(route.graph)} nodes · planned in {elapsed:.2f}s"
        self.draw()

    def _plan_route(self, start: Position, goal: Position, config: PlannerConfig) -> Route:
        """Plan with a cached graph, rebuilt only when the search settings change."""
        if self._planner is None or self._planner.config != config:
            self._planner = CachedPlanner(self.map.water, config)
        return self._planner.plan(start, goal, self.model)

    # ── drawing ───────────────────────────────────────────────────────────────

    def draw(self) -> None:
        """Redraw the map: water, graph overlay, navigable area, wind, route, start and goal.

        Keeps the user's zoom. The sliders are not part of this; see _blit_sliders.
        """
        # Preserve the user's zoom across redraws.
        had_view = self.ax.has_data()
        xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.clear()

        draw_water(self.ax, self.map.water)

        if self.show_graph and self.graph:
            plot_graph(self.ax, self.graph)
        if self.navigable is not None:
            draw_navigable(self.ax, self.navigable)

        draw_wind(self.ax, self.map.bounds, self.span, self.model)
        draw_path(self.ax, self.path, self.span)

        if self.start:
            self.ax.plot(*self.start, "go", markersize=10, zorder=8, label="Start")
        if self.goal:
            self.ax.plot(*self.goal, "ro", markersize=10, zorder=8, label="Goal")

        self.ax.set_aspect("equal")
        self.ax.set_facecolor(LAND_COLOR)
        title = f"{self.status}          {self.stats}" if self.stats else self.status
        self.ax.set_title(title, fontsize=10)
        if self.start or self.goal:
            self.ax.legend(loc="lower left", fontsize=8)

        if had_view:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        else:
            x0, y0, x1, y1 = self.map.bounds
            pad = self.PAD * self.span
            self.ax.set_xlim(x0 - pad, x1 + pad)
            self.ax.set_ylim(y0 - pad, y1 + self.HEADROOM * self.span)

        self.fig.canvas.draw_idle()


def main() -> None:
    """Entry point: ``python -m graph_route_planner.viewer [map] [options]``; see the module."""
    ap = argparse.ArgumentParser(description="Interactive sailing route planner")
    ap.add_argument("map", nargs="?", default=str(DEFAULT_MAP),
                    help="map name from maps/catalog.yaml, KML file in maps/, or path")
    ap.add_argument("--wind", type=float, default=0.0,
                    help="bearing the wind blows FROM, degrees (0 = north)")
    ap.add_argument("--margin", type=float, default=VIEWER_DEFAULTS.margin)
    ap.add_argument("--grid", type=float, default=None,
                    help="tacking-grid spacing, metres (default: scaled to the map)")
    ap.add_argument("--merge", type=float, default=VIEWER_DEFAULTS.merge_threshold)
    ap.add_argument("--min-leg", type=float, default=VIEWER_DEFAULTS.min_leg_distance,
                    help="shortest leg to consider, metres (0 disables)")
    ap.add_argument("--max-leg", type=float, default=None,
                    help="longest leg to consider, metres (default: the map's span, "
                         f"or {LARGE_MAP_MAX_LEG:g} on maps over {LARGE_MAP_SPAN:g} m)")
    ap.add_argument("-v", "--verbose", action="store_true", help="log planner internals")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(message)s")

    sail_map = load_map(args.map)
    model = SailingModel.from_bearing(args.wind)
    grid, max_leg = search_defaults(sail_map, args.grid, args.max_leg)
    print(f"Loaded '{sail_map.name}': {len(sail_map.features)} features, "
          f"{len(sail_map.components)} navigable body(ies); grid {grid:g} m, "
          f"max leg {'map span' if max_leg is None else f'{max_leg:g} m'}")
    print("Click water to set start, click again for goal.")

    config = PlannerConfig(margin=args.margin, grid_spacing=grid,
                           merge_threshold=args.merge,
                           min_leg_distance=args.min_leg,
                           max_leg_distance=max_leg)
    RoutePlannerViewer(sail_map, model=model, config=config)
    plt.show()


if __name__ == "__main__":
    main()
