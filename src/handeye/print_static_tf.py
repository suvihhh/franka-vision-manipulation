#!/usr/bin/env python3
"""Print a static TF command. Optionally convert optical -> camera root."""
import argparse
import json
import shlex
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener, TransformException

from fr3_handeye_calibrate import transform_to_matrix, rotation_to_quaternion


def print_command(T, parent, child):
    xyz, q = T[:3, 3], rotation_to_quaternion(T[:3, :3])
    command = ["ros2", "run", "tf2_ros", "static_transform_publisher"]
    for key, value in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), [*xyz, *q]):
        command += ["--" + key, f"{value:.12g}"]
    command += ["--frame-id", parent, "--child-frame-id", child]
    print("# Review TF first: this child must not already have another parent/publisher.")
    print("# This program only prints; it does not publish TF.")
    print(shlex.join(command))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result")
    parser.add_argument("--camera-root",
                        help="Actual camera root from TF, e.g. camera_link")
    args = parser.parse_args()
    data = json.load(open(args.result, encoding="utf-8"))
    transform = data["transform"]
    parent, optical = transform["parent_frame"], transform["child_frame"]
    if args.camera_root in (parent, optical):
        parser.error("Specify the camera's distinct root link, not optical or robot frame")
    T_parent_optical = np.asarray(transform["matrix_row_major"], dtype=float)
    if args.camera_root is None:
        print_command(T_parent_optical, parent, optical)
        return
    rclpy.init()
    node = Node("handeye_static_tf_command")
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    tf = None
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
            try:
                tf = buffer.lookup_transform(args.camera_root, optical, Time())
                break
            except TransformException:
                pass
        if tf is None:
            raise RuntimeError(f"Missing camera internal TF {args.camera_root} <- {optical}; start camera driver")
        # parent_T_optical = parent_T_root @ root_T_optical
        T = T_parent_optical @ np.linalg.inv(transform_to_matrix(tf))
        print_command(T, parent, args.camera_root)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
