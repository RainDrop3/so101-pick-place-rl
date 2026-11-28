"""Launch the Jetson Topic publisher and remote Trigger Service server."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Build the Jetson bringup launch description."""
    return LaunchDescription(
        [
            # CLI에서 reliability:=reliable 또는 reliability:=best_effort로 변경할 수 있다.
            DeclareLaunchArgument(
                "reliability",
                default_value="reliable",
                description="QoS reliability for /joint_states",
            ),
            Node(
                package="week04_pc_jetson_comm",
                executable="joint_state_publisher",
                name="joint_state_publisher",
                output="screen",
                parameters=[
                    {"reliability": LaunchConfiguration("reliability")}
                ],
            ),
            # TODO: joint_state_server를 등록하시오.
        ]
    )
