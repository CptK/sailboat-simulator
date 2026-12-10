"""protocol_bridge_node with the launch arguments launch_graph.py passes (sim:=unity)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = {
        'scenario': ('', 'Scenario file (sent inline) or a name the simulator knows'),
        'url': ('ws://127.0.0.1:8765', "The simulator's WebSocket"),
        'realtime_factor': ('1.0', 'Simulated seconds per wall-clock second'),
        'step': ('0.04', 'Simulated seconds per lockstep step'),
        'seed': ('0', 'Weather seed'),
        'wave_height': ('-1.0', 'Load option wave_height in metres; < 0 keeps the scenario\'s'),
        'hazards': ('false', "The simulator's hazards (barrels, whales, ...)"),
        'opponent': ('false', "The simulator's own bot as a second boat"),
        'wind_source': ('boat', '/sense/wind: the wind at the boat, or the scenario\'s mean'),
        'sensors': ('', "What a policy is given: a preset (full, navigator, sailor, vla) or "
                        "'gps,compass,...'; empty: the scenario's own"),
        'instruction': ('', "The task in words for /mission/instruction; empty: the scenario's"),
        'camera_rate': ('2.0', 'Camera images per simulated second (each costs a render)'),
        'camera_width': ('224', 'Camera image width, pixels'),
        'camera_height': ('224', 'Camera image height, pixels'),
    }
    types = {'realtime_factor': float, 'step': float, 'seed': int, 'wave_height': float,
             'hazards': bool, 'opponent': bool, 'camera_rate': float, 'camera_width': int,
             'camera_height': int, 'sensors': str, 'instruction': str}   # str: kept as written (also empty)
    declared = [DeclareLaunchArgument(name, default_value=default, description=text)
                for name, (default, text) in args.items()]
    params = {name: (ParameterValue(LaunchConfiguration(name), value_type=types[name])
                     if name in types else LaunchConfiguration(name)) for name in args}
    params.update({'publish_clock': True, 'publish_mission': True})
    return LaunchDescription([
        *declared,
        Node(package='protocol_bridge', executable='protocol_bridge_node', name='protocol_bridge_node',
             output='screen', parameters=[params]),
    ])
