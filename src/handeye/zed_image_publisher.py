#!/usr/bin/env python3
"""Publish ZED rectified LEFT images and matching pinhole CameraInfo for calibration.

No depth/tracking, robot commands or TF are published. Uses a distinct optical
frame to avoid colliding with an existing, unverified camera installation TF.
"""
import argparse
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


FRAME = "handeye_zed_left_optical_frame"


def make_messages(bgra, stamp_ns, fx, fy, cx, cy):
    pixels = np.ascontiguousarray(bgra, dtype=np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("Expected ZED BGRA8 image")
    height, width = pixels.shape[:2]
    stamp = Time(sec=int(stamp_ns // 1_000_000_000), nanosec=int(stamp_ns % 1_000_000_000))
    msg = Image(height=height, width=width, encoding="bgra8", step=width*4,
                is_bigendian=0, data=pixels.tobytes())
    msg.header.stamp = stamp
    msg.header.frame_id = FRAME
    info = CameraInfo(height=height, width=width, distortion_model="plumb_bob")
    info.header = msg.header
    # VIEW.LEFT is rectified: use calibration_parameters, NOT *_raw.
    info.k = [float(fx), 0., float(cx), 0., float(fy), float(cy), 0., 0., 1.]
    info.d = [0.] * 5
    info.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
    info.p = [float(fx), 0., float(cx), 0., 0., float(fy), float(cy), 0., 0., 0., 1., 0.]
    return msg, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", type=int, default=0, help="Optional ZED serial number")
    parser.add_argument("--check", action="store_true", help="Check imports only; do not open camera")
    args = parser.parse_args()
    import pyzed.sl as sl
    if args.check:
        print(f"ZED SDK {sl.Camera.get_sdk_version()}, rclpy and NumPy imports OK")
        return
    rclpy.init()
    node = Node("handeye_zed_image_publisher")
    images = node.create_publisher(Image, "/handeye/zed/left/image_rect_color", qos_profile_sensor_data)
    infos = node.create_publisher(CameraInfo, "/handeye/zed/left/camera_info", qos_profile_sensor_data)
    camera = sl.Camera()
    try:
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.camera_fps = 30
        init.depth_mode = sl.DEPTH_MODE.NONE
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init.coordinate_units = sl.UNIT.METER
        if args.serial:
            init.set_from_serial_number(args.serial)
        error = camera.open(init)
        if error != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Cannot open ZED: {error}. Close other camera consumers first.")
        cfg = camera.get_camera_information()
        intr = cfg.camera_configuration.calibration_parameters.left_cam
        node.get_logger().info(f"ZED serial={cfg.serial_number}; HD720/30; rectified LEFT; "
                               f"frame={FRAME}; fx={intr.fx:.3f}, fy={intr.fy:.3f}")
        mat = sl.Mat()
        last_stamp = 0
        last_success = time.monotonic()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.)
            if camera.grab() != sl.ERROR_CODE.SUCCESS:
                if time.monotonic() - last_success > 5:
                    raise RuntimeError("No successful ZED frame for 5 seconds")
                time.sleep(.01)
                continue
            camera.retrieve_image(mat, sl.VIEW.LEFT)
            stamp_ns = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            if stamp_ns <= last_stamp:
                continue
            age = (node.get_clock().now().nanoseconds - stamp_ns) / 1e9
            if not -0.1 <= age <= .5:
                raise RuntimeError(f"ZED image timestamp differs from ROS clock by {age:.3f}s")
            image, info = make_messages(mat.get_data(), stamp_ns, intr.fx, intr.fy, intr.cx, intr.cy)
            infos.publish(info)
            images.publish(image)
            last_stamp = stamp_ns
            last_success = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
