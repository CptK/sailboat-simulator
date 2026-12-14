#!/usr/bin/env bash
# Sail the Unity game's boat live with the ROS stack: planner, route follower,
# controller and protocol_bridge_node as separate ROS processes beside the game, the
# simulator stepped at real speed (launch_graph.py sim:=unity).
#
#   scripts/sim/unity_live.sh                         # scenarios/unity_sprint.yaml
#   scripts/sim/unity_live.sh unity_archipelago opponent:=true
#   scripts/sim/unity_live.sh --stop                  # stop the container
#
# The Unity editor's "SailSim / Race the ROS stack" menu runs this; by hand,
# first start the game's server (SailSim / Play with protocol server).
#
# Runs in Docker, in the published image (ghcr.io/cptk/sailboat-simulator:main,
# pulled on first use; `docker pull` it for a newer one). The repository is
# mounted at /ws and built there, into Docker volumes, so local edits are what
# runs. Extra arguments are
# launch arguments for launch_graph.py (e.g. realtime_factor:=2 seed:=3
# wave_height:=1.5 hazards:=true opponent:=true).
#
# Environment: SAIL_ROS_IMAGE, SAIL_ROS_CONTAINER, SAIL_UNITY_URL
# (default ws://host.docker.internal:8765, the host seen from the container).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
IMAGE="${SAIL_ROS_IMAGE:-ghcr.io/cptk/sailboat-simulator:main}"
NAME="${SAIL_ROS_CONTAINER:-sailboat-unity-live}"
URL="${SAIL_UNITY_URL:-ws://host.docker.internal:8765}"
# GUI apps (the Unity editor) start without the shell's PATH
export PATH="$PATH:/usr/local/bin:/opt/homebrew/bin:/Applications/Docker.app/Contents/Resources/bin"

if [[ "${1:-}" == "--stop" ]]; then
  docker stop -t 3 "$NAME" >/dev/null 2>&1 || true
  echo "stopped $NAME"
  exit 0
fi

SCENARIO="${1:-unity_sprint}"
shift || true
if [[ -f "$SCENARIO" ]]; then
  SCENARIO_PATH="$(cd "$(dirname "$SCENARIO")" && pwd)/$(basename "$SCENARIO")"
else
  SCENARIO_PATH="$REPO/scenarios/${SCENARIO%.yaml}.yaml"
fi
[[ -f "$SCENARIO_PATH" ]] || { echo "no scenario $SCENARIO ($SCENARIO_PATH)" >&2; exit 1; }
case "$SCENARIO_PATH" in
  "$REPO"/*) IN_CONTAINER="/ws/${SCENARIO_PATH#"$REPO"/}" ;;
  *) echo "the scenario must be inside $REPO (it is mounted at /ws)" >&2; exit 1 ;;
esac
MAP="$(sed -n 's/^map:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$SCENARIO_PATH" | head -1)"
GRID="$(sed -n 's/^[[:space:]]*grid_spacing:[[:space:]]*\([0-9.]*\).*/\1/p' "$SCENARIO_PATH" | head -1)"

docker info >/dev/null 2>&1 || { echo "Docker is not running: start Docker Desktop" >&2; exit 1; }
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "pulling $IMAGE (once) ..."
  docker pull -q "$IMAGE"
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
# The build volumes are only valid for the image they were built in (it holds ROS)
IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE")"

echo "ROS stack: scenario $(basename "$SCENARIO_PATH"), map $MAP, simulator $URL"
exec docker run --rm --init --name "$NAME" \
  -v "$REPO":/ws -v sail-unity-build:/ws/build -v sail-unity-install:/ws/install -v sail-unity-log:/ws/log \
  -w /ws -e PYTHONPATH=/ws/src/sim_protocol -e PYTHONUNBUFFERED=1 -e IMAGE_ID="$IMAGE_ID" \
  "$IMAGE" bash -c "
    if [[ \"\$(cat build/.image 2>/dev/null)\" != \"\$IMAGE_ID\" ]]; then
      echo 'new image: rebuilding the ROS packages from scratch'
      rm -rf build/* build/.image install/* log/*
      echo \"\$IMAGE_ID\" > build/.image
    fi
    python3 -c 'import pydantic, websockets, yaml' 2>/dev/null ||
      { echo 'Error: $IMAGE predates the simulator protocol (no pydantic/websockets): docker pull $IMAGE' >&2; exit 1; }
    source /opt/ros/jazzy/setup.bash &&
    colcon build --packages-select boat_msgs sail_maps graph_route_planner route_follower controller mujoco_sim protocol_bridge > /tmp/build.txt 2>&1 || { cat /tmp/build.txt; exit 1; }
    source install/setup.bash &&
    echo 'ROS stack built; launching' &&
    exec ros2 launch launch/launch_graph.py sim:=unity scenario:=$IN_CONTAINER map:=$MAP \
      ${GRID:+grid_spacing:=$GRID} unity_url:=$URL realtime_factor:=1.0 render_mode:=none $*"
