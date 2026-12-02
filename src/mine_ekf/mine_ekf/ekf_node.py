"""Stub ROS 2 node for the custom EKF with online calibration and degeneracy weighting."""

import rclpy
from rclpy.node import Node


class MineEkfNode(Node):
    def __init__(self) -> None:
        super().__init__("mine_ekf_node")
        self.get_logger().info("mine_ekf_node initialized (stub — ready for implementation).")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MineEkfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
