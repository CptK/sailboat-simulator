#!/usr/bin/env bash
# Run every test suite of the repository, each in its own pytest run, and report which failed.
#
#   scripts/run_tests.sh                  # all suites
#   scripts/run_tests.sh src/mujoco_sim   # only suites whose path starts with this
#
# Needs the built workspace (colcon build), as in the Docker image, where CI runs it after the
# build (.github/workflows/docker-publish.yml):
#
#   docker run --rm ghcr.io/cptk/sailboat-simulator:main bash scripts/run_tests.sh
#
# The packages are imported from src/ ahead of install/, so uncommitted changes are what is
# tested; the messages (boat_msgs) come from install/. Suites run one by one because test files
# in different folders share names. Tests that need the Unity game skip themselves without it.
# Exits 1 if any suite failed.

set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

set +u                                     # the ROS setup scripts read unset variables
source /opt/ros/jazzy/setup.bash
[ -f install/setup.bash ] && source install/setup.bash
set -u

for pkg in src/*/; do
    PYTHONPATH="$REPO/${pkg%/}:${PYTHONPATH:-}"
done
export PYTHONPATH
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

SUITES=(
    src/sim_protocol/test
    src/protocol_bridge/test
    src/mujoco_sim/test
    src/graph_route_planner/test
    src/route_follower/test
    src/route_planner/test
    src/vision_pilot/test
    scripts/scenarios
    scripts/sim/test_closed_loop.py
)

failed=()
for suite in "${SUITES[@]}"; do
    [[ "$suite" == "${1:-}"* ]] || continue
    echo "=== $suite"
    python3 -m pytest -q -p no:cacheprovider "$suite" || failed+=("$suite")
done

echo
if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}"
    exit 1
fi
echo "All test suites passed."
