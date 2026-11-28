#!/usr/bin/env python3
"""Call the Jetson Trigger service from the PC."""

import sys

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger


class JointStateServiceClient(Node):
    """Request the Jetson's latest joint positions once."""
    # TODO: 3주차 코드를 참고하여, JointStateServiceClient 완성하시오.

def main(args=None) -> None:
    """Run one remote service request."""
    rclpy.init(args=args)
    node = None
    exit_code = 1
    try:
        node = JointStateServiceClient()
        exit_code = 0 if node.request_once() else 1
    except (KeyboardInterrupt, RuntimeError) as exc:
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(str(exc), file=sys.stderr)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
