#!/usr/bin/env python3
"""Receive the Jetson joint-state Topic on the PC with fixed RELIABLE QoS."""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, QoSReliabilityPolicy)
from sensor_msgs.msg import JointState

class JointStateListener(Node):
    """Print remote Topic data at a readable rate."""

    def __init__(self) -> None:
        super().__init__("joint_state_listener")

        # TODO: create_subscription()을 사용하여 JointState 타입으로
        # "/joint_states"를 구독하고 QoS Reliability를 RELIABLE로 고정하시오.

    def _on_state(self, message: JointState) -> None:
        values = " | ".join(
            f"{name}={float(position):+.3f}rad "
            f"({math.degrees(float(position)):+.1f}deg)"
            for name, position in zip(message.name, message.position)
        )
        self.get_logger().info(values)

def main(args=None) -> None:
    rclpy.init(args=args)
    node = JointStateListener()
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
