#!/usr/bin/env python3
"""Publish real PhysicAI Arm joint states on the Jetson."""

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import JointState

from .hardware_interface import FeetechReader, load_joint_config


def joint_state_qos(reliability: str, publisher_node: Node) -> QoSProfile:
    qos_profile = QoSProfile(depth=10)

    reliability = reliability.strip().lower()
    if reliability == "reliable":
        qos_profile.reliability = QoSReliabilityPolicy.RELIABLE
    elif reliability == "best_effort":
        qos_profile.reliability = QoSReliabilityPolicy.BEST_EFFORT
    else:
        publisher_node.get_logger().warning(
            f"알 수 없는 QoS 설정 '{reliability}'. "
            "기본값인 reliable을 사용합니다."
        )
        qos_profile.reliability = QoSReliabilityPolicy.RELIABLE

    return qos_profile


class JointStatePublisher(Node):
    """Own /dev/ttyACM0 and expose measured joints to the DDS network."""

    def __init__(self) -> None:
        super().__init__("joint_state_publisher")
        config_path = (
            get_package_share_directory("week04_pc_jetson_comm")
            + "/config/joints.yaml"
        )
        self._config = load_joint_config(config_path)
        self._reader = FeetechReader(self._config)

        self.declare_parameter("reliability", "reliable")
        reliability = str(self.get_parameter("reliability").value)

        # TODO: Publisher와 Timer를 생성하여 JointState 메시지를 "/joint_states"에 발행하시오.
        # Publisher의 QoS에는 reliability와 joint_state_qos()를 사용하시오.

    def _publish_state(self) -> None:
        try:
            positions = self._reader.read_positions()
        except Exception as exc:
            self.get_logger().error(f"관절값 읽기 실패: {exc}")
            return
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(self._config.joint_names)
        message.position = list(positions)
        self._publisher.publish(message)

    def destroy_node(self):
        self._reader.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = JointStatePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
