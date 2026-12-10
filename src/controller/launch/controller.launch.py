from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution



def generate_launch_description():
    parameters_file = PathJoinSubstitution([
        FindPackageShare('controller'),
        'resource',
        'parameters.yaml',
    ])

    # True when the simulation publishes /clock (launch_graph.py): timers then
    # tick in simulated time.
    use_sim_time_arg = DeclareLaunchArgument('use_sim_time', default_value='false')

    # A parameter file for the simulated boat, over parameters.yaml (launch_graph.py
    # sim:=unity passes src/protocol_bridge/resource/unity_profile.yaml). The default
    # is parameters.yaml itself: nothing changes.
    profile_arg = DeclareLaunchArgument('profile', default_value=parameters_file)

    controller_node = Node(
        package='controller',
        executable='controller_node',
        name='controller_node',
        output='screen',
        parameters=[parameters_file, LaunchConfiguration('profile'), {'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}],
    )

    return LaunchDescription([
        use_sim_time_arg,
        profile_arg,
        controller_node,
    ])
