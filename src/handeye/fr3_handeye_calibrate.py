#!/usr/bin/env python3
"""Interactive FR3 hand-eye calibration using ROS 2 TF and OpenCV ChArUco.

The node never commands the robot.  It detects a ChArUco board in the camera
image, reads base_T_ee from TF, and stores a pair when the user presses C.

Controls in the OpenCV window:
  c / SPACE  capture a sample
  u          undo the last sample
  s          solve and save the calibration
  v          validate the current pose without adding it to the fit
  q / ESC    quit
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rclpy
from charuco_common import make_charuco_board, make_dictionary
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def quaternion_to_rotation(x: float, y: float, z: float, w: float) -> np.ndarray:
    q = np.asarray([x, y, z, w], dtype=np.float64)
    n = float(q @ q)
    if n < 1e-15:
        raise ValueError("TF contains a zero quaternion")
    q *= math.sqrt(2.0 / n)
    q = np.outer(q, q)
    return np.array(
        [
            [1.0 - q[1, 1] - q[2, 2], q[0, 1] - q[2, 3], q[0, 2] + q[1, 3]],
            [q[0, 1] + q[2, 3], 1.0 - q[0, 0] - q[2, 2], q[1, 2] - q[0, 3]],
            [q[0, 2] - q[1, 3], q[1, 2] + q[0, 3], 1.0 - q[0, 0] - q[1, 1]],
        ],
        dtype=np.float64,
    )


def rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Return an [x, y, z, w] unit quaternion."""
    rvec = cv2.Rodrigues(np.asarray(R, dtype=np.float64))[0].ravel()
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return np.array([0., 0., 0., 1.])
    q = np.r_[rvec * (math.sin(angle / 2) / angle), math.cos(angle / 2)]
    return q / np.linalg.norm(q)


def image_to_bgr(msg: Image) -> np.ndarray:
    """Decode common 8-bit raw Image encodings, including row padding.

    Avoids loading the cv_bridge binary compiled against a different NumPy ABI.
    Compressed, Bayer, YUV and depth images deliberately require another topic.
    """
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}
    if msg.encoding not in channels:
        raise ValueError(f"Unsupported encoding {msg.encoding!r}; use raw RGB/BGR/mono8")
    c = channels[msg.encoding]
    if msg.width <= 0 or msg.height <= 0 or msg.step < msg.width * c:
        raise ValueError("Invalid Image dimensions/step")
    data = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if data.size != msg.height * msg.step:
        raise ValueError("Image data length does not match height * step")
    a = data.reshape(msg.height, msg.step)[:, :msg.width*c]
    a = a.reshape(msg.height, msg.width, c).copy()
    if msg.encoding == "bgr8":
        return a
    conversion = {"rgb8": cv2.COLOR_RGB2BGR, "bgra8": cv2.COLOR_BGRA2BGR,
                  "rgba8": cv2.COLOR_RGBA2BGR, "mono8": cv2.COLOR_GRAY2BGR}
    return cv2.cvtColor(a, conversion[msg.encoding])


def check_excitation(poses: Sequence[np.ndarray]) -> None:
    """Reject pure translation and effectively single-axis rotation datasets."""
    vectors = [cv2.Rodrigues(poses[0][:3, :3].T @ T[:3, :3])[0].ravel()
               for T in poses[1:]]
    singular = np.linalg.svd(np.asarray(vectors), compute_uv=False)
    if len(singular) < 2 or singular[1] < 0.10:
        raise RuntimeError("Insufficient multi-axis rotation: add tilted poses around different axes")


def transform_to_matrix(msg: TransformStamped) -> np.ndarray:
    t = msg.transform.translation
    q = msg.transform.rotation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quaternion_to_rotation(q.x, q.y, q.z, q.w)
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def rt_to_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def mean_transform(transforms: Sequence[np.ndarray]) -> np.ndarray:
    mean = np.eye(4, dtype=np.float64)
    mean[:3, 3] = np.mean([T[:3, 3] for T in transforms], axis=0)
    M = np.sum([T[:3, :3] for T in transforms], axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    mean[:3, :3] = R
    return mean


def rotation_angle_deg(R: np.ndarray) -> float:
    cos_angle = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cos_angle))


def residuals(transforms: Sequence[np.ndarray]) -> Dict[str, float]:
    center = mean_transform(transforms)
    translation = np.array(
        [np.linalg.norm(T[:3, 3] - center[:3, 3]) for T in transforms]
    )
    rotation = np.array(
        [rotation_angle_deg(center[:3, :3].T @ T[:3, :3]) for T in transforms]
    )
    return {
        "translation_rms_m": float(np.sqrt(np.mean(translation**2))),
        "translation_max_m": float(np.max(translation)),
        "rotation_rms_deg": float(np.sqrt(np.mean(rotation**2))),
        "rotation_max_deg": float(np.max(rotation)),
    }


class HandEyeNode(Node):
    def __init__(self) -> None:
        super().__init__("fr3_opencv_handeye")
        self.declare_parameter("mode", "eye_in_hand")
        self.declare_parameter("base_frame", "fr3_link0")
        self.declare_parameter("ee_frame", "fr3_link8")
        self.declare_parameter("image_topic", "/camera/camera/color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")
        self.declare_parameter("dictionary", "5X5_100")
        self.declare_parameter("squares_x", 7)
        self.declare_parameter("squares_y", 5)
        self.declare_parameter("square_length_m", 0.030)
        self.declare_parameter("marker_length_m", 0.022)
        self.declare_parameter("method", "park")
        self.declare_parameter("minimum_samples", 12)
        self.declare_parameter("output_file", "handeye_result.json")
        self.declare_parameter("max_reprojection_px", 1.0)
        self.declare_parameter("max_age_s", 0.5)
        self.declare_parameter("settle_seconds", 1.0)
        self.declare_parameter("headless", False)

        self.mode = str(self.get_parameter("mode").value)
        if self.mode not in ("eye_in_hand", "eye_to_hand"):
            raise ValueError("mode must be 'eye_in_hand' or 'eye_to_hand'")
        self.base_frame = str(self.get_parameter("base_frame").value)
        self.ee_frame = str(self.get_parameter("ee_frame").value)
        self.method = str(self.get_parameter("method").value).lower()
        if self.method not in METHODS:
            raise ValueError(f"method must be one of: {sorted(METHODS)}")
        self.minimum_samples = int(self.get_parameter("minimum_samples").value)
        self.output_file = Path(str(self.get_parameter("output_file").value)).expanduser()
        self.samples_file = self.output_file.with_name(self.output_file.stem + "_samples.json")
        # A fresh run must never silently overwrite a previous calibration.
        if self.output_file.exists() or self.samples_file.exists():
            raise ValueError("Output/session already exists; choose a new output_file")
        self.headless = bool(self.get_parameter("headless").value)

        dictionary = make_dictionary(str(self.get_parameter("dictionary").value))
        self.board = make_charuco_board(
            int(self.get_parameter("squares_x").value),
            int(self.get_parameter("squares_y").value),
            float(self.get_parameter("square_length_m").value),
            float(self.get_parameter("marker_length_m").value),
            dictionary,
        )
        self.dictionary = dictionary
        self.charuco_detector = (
            cv2.aruco.CharucoDetector(self.board)
            if hasattr(cv2.aruco, "CharucoDetector")
            else None
        )

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.camera_matrix: Optional[np.ndarray] = None
        self.distortion: Optional[np.ndarray] = None
        self.camera_frame = ""
        self.latest_display: Optional[np.ndarray] = None
        self.latest_camera_T_target: Optional[np.ndarray] = None
        self.latest_base_T_ee: Optional[np.ndarray] = None
        self.latest_detection_time = 0.0
        self.samples: List[Tuple[np.ndarray, np.ndarray]] = []
        self.sample_metadata = []
        self.latest_metadata = {}
        self.latest_image_stamp = None
        self.image_size = None
        self.last_image_time = 0.0
        self.stable_anchor = None
        self.stable_since = 0.0
        self.last_pose_time = 0.0
        self.solution = None
        self.reference = None
        self.validation_results = []
        self.status = "Waiting for image and CameraInfo"

        image_topic = str(self.get_parameter("image_topic").value)
        info_topic = str(self.get_parameter("camera_info_topic").value)
        self.create_subscription(CameraInfo, info_topic, self.on_camera_info, qos_profile_sensor_data)
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_timer(0.03, self.gui_timer)
        self.create_timer(5.0, self.report_status)
        self.get_logger().info(
            f"Mode={self.mode}; TF={self.base_frame} <- {self.ee_frame}; "
            f"image={image_topic}; camera_info={info_topic}"
        )
        self.get_logger().info("Keys: C/SPACE capture, U undo, S solve, V validate, Q/ESC quit")

    def report_status(self):
        if time.monotonic() - self.last_image_time > 3:
            self.get_logger().warning("No recent image: check topic name, driver and ROS discovery")
        else:
            self.get_logger().info(self.status)

    def on_camera_info(self, msg: CameraInfo) -> None:
        K = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        D = np.asarray(msg.d, dtype=np.float64).reshape(-1, 1)
        frame = msg.header.frame_id.strip()
        valid = (frame and msg.width > 0 and msg.height > 0 and
                 np.isfinite(K).all() and np.isfinite(D).all() and
                 K[0, 0] > 0 and K[1, 1] > 0 and
                 msg.distortion_model in ("plumb_bob", "rational_polynomial") and
                 D.size in (0, 4, 5, 8, 12, 14))
        if not valid:
            if self.samples:
                raise RuntimeError("CameraInfo became invalid during sampling; start a new session")
            self.camera_matrix = None
            self.status = "Invalid CameraInfo: need calibrated raw pinhole image, nonempty optical frame"
            return
        if self.samples and (frame != self.camera_frame or
                (msg.width, msg.height) != self.image_size or
                not np.allclose(K, self.camera_matrix) or
                D.shape != self.distortion.shape or not np.allclose(D, self.distortion)):
            raise RuntimeError("Camera intrinsics/frame changed during sampling; start a new session")
        self.camera_matrix, self.distortion = K, D
        self.image_size = (msg.width, msg.height)
        self.camera_frame = frame
        if self.charuco_detector is not None:
            params = cv2.aruco.CharucoParameters()
            params.cameraMatrix, params.distCoeffs = K, D
            self.charuco_detector.setCharucoParameters(params)

    def detect_charuco(self, gray: np.ndarray):
        if self.charuco_detector is not None:
            charuco_corners, charuco_ids, corners, ids = (
                self.charuco_detector.detectBoard(gray)
            )
            if charuco_ids is None or len(charuco_ids) < 6:
                return None, None, corners, ids
            return charuco_corners, charuco_ids, corners, ids

        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary)
        if ids is None or len(ids) < 2:
            return None, None, corners, ids
        count, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners,
            ids,
            gray,
            self.board,
            cameraMatrix=self.camera_matrix,
            distCoeffs=self.distortion,
        )
        if charuco_ids is None or count is None or int(count) < 6:
            return None, None, corners, ids
        return charuco_corners, charuco_ids, corners, ids

    def estimate_target_pose(self, charuco_corners, charuco_ids):
        board_corners = (self.board.getChessboardCorners() if
                         hasattr(self.board, "getChessboardCorners") else self.board.chessboardCorners)
        objects = np.asarray(board_corners)[charuco_ids.ravel()]
        if np.linalg.matrix_rank(objects - objects.mean(axis=0), tol=1e-6) < 2:
            raise ValueError("Detected corners are collinear")
        ok, rvec, tvec = cv2.solvePnP(objects, charuco_corners,
                                    self.camera_matrix, self.distortion)
        if not ok or not np.isfinite(tvec).all() or tvec[2, 0] <= 0:
            raise ValueError("PnP failed or target is behind camera")
        reproj, _ = cv2.projectPoints(objects, rvec, tvec, self.camera_matrix, self.distortion)
        self.reprojection_px = float(np.sqrt(np.mean(np.sum(
            (reproj.reshape(-1, 2) - charuco_corners.reshape(-1, 2))**2, axis=1))))
        if self.reprojection_px > float(self.get_parameter("max_reprojection_px").value):
            raise ValueError(f"High reprojection error: {self.reprojection_px:.2f}px")
        return ok, rvec, tvec

    def on_image(self, msg: Image) -> None:
        self.last_image_time = time.monotonic()
        self.latest_camera_T_target = None
        self.latest_base_T_ee = None
        if self.camera_matrix is None or self.distortion is None:
            self.status = "Waiting for valid CameraInfo"
            return
        try:
            image = image_to_bgr(msg)
        except Exception as exc:
            self.status = f"Image conversion failed: {exc}"
            return
        if msg.header.frame_id != self.camera_frame or (msg.width, msg.height) != self.image_size:
            self.status = "Image and CameraInfo frame/dimensions do not match"
            return
        stamp = Time.from_msg(msg.header.stamp)
        age = (self.get_clock().now().nanoseconds - stamp.nanoseconds) / 1e9
        if stamp.nanoseconds == 0 or age < -0.1 or age > float(self.get_parameter("max_age_s").value):
            self.status = f"Image timestamp stale/future ({age:.3f}s); check clocks/use_sim_time"
            return

        display = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        charuco_corners, charuco_ids, marker_corners, marker_ids = self.detect_charuco(gray)
        if marker_ids is not None:
            cv2.aruco.drawDetectedMarkers(display, marker_corners, marker_ids)

        detected = False
        self.status = "Show ChArUco board: need >= 6 non-collinear corners"
        if charuco_ids is not None:
            cv2.aruco.drawDetectedCornersCharuco(display, charuco_corners, charuco_ids)
            try:
                ok, rvec, tvec = self.estimate_target_pose(charuco_corners, charuco_ids)
            except (ValueError, cv2.error) as exc:
                self.status = str(exc)
                ok = False
            if ok:
                cv2.drawFrameAxes(
                    display,
                    self.camera_matrix,
                    self.distortion,
                    rvec,
                    tvec,
                    float(self.get_parameter("square_length_m").value) * 2.0,
                )
                R, _ = cv2.Rodrigues(rvec)
                try:
                    tf_msg = self.tf_buffer.lookup_transform(
                        self.base_frame,
                        self.ee_frame,
                        stamp,
                    )
                    self.latest_camera_T_target = rt_to_matrix(R, tvec)
                    self.latest_base_T_ee = transform_to_matrix(tf_msg)
                    self.latest_detection_time = time.monotonic()
                    self.latest_image_stamp = stamp.nanoseconds
                    self.latest_metadata = {"image_stamp_ns": stamp.nanoseconds,
                        "reprojection_px": self.reprojection_px,
                        "corner_count": len(charuco_ids)}
                    now = time.monotonic()
                    B = self.latest_base_T_ee
                    if (self.stable_anchor is None or now - self.last_pose_time > 0.5 or
                            np.linalg.norm(B[:3, 3] - self.stable_anchor[:3, 3]) > 0.001 or
                            rotation_angle_deg(self.stable_anchor[:3, :3].T @ B[:3, :3]) > 0.2):
                        self.stable_anchor, self.stable_since = B.copy(), now
                    self.last_pose_time = now
                    self.status = ("READY - C capture / V validate" if
                        now - self.stable_since >= float(self.get_parameter("settle_seconds").value)
                        else "Wait: robot settling")
                    detected = True
                except TransformException as exc:
                    self.status = "TF at image timestamp unavailable: " + str(exc)[:110]
                    cv2.putText(
                        display,
                        f"TF unavailable: {str(exc)[:65]}",
                        (15, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                    )

        color = (0, 200, 0) if detected else (0, 0, 255)
        status = self.status
        cv2.putText(display, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(
            display,
            f"samples: {len(self.samples)}  mode: {self.mode}  method: {self.method}",
            (15, display.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        self.latest_display = display

    def ready(self) -> bool:
        age = time.monotonic() - self.latest_detection_time
        if (
            self.latest_camera_T_target is None
            or self.latest_base_T_ee is None
            or age > 0.5 or self.latest_image_stamp is None
        ):
            self.get_logger().warning("No fresh board pose and robot TF; sample not captured")
            return False
        if (self.get_clock().now().nanoseconds - self.latest_image_stamp) / 1e9 > float(
                self.get_parameter("max_age_s").value):
            self.get_logger().warning("Image expired; wait for a new frame")
            return False
        if time.monotonic() - self.stable_since < float(self.get_parameter("settle_seconds").value):
            self.get_logger().warning("Wait for the robot to stop and settle")
            return False
        return True

    def capture(self) -> None:
        if not self.ready():
            return
        B = self.latest_base_T_ee
        for old, _ in self.samples:
            if (np.linalg.norm(B[:3, 3] - old[:3, 3]) < 0.005 and
                    rotation_angle_deg(old[:3, :3].T @ B[:3, :3]) < 3):
                self.get_logger().warning("Pose almost duplicates an existing sample; move/rotate first")
                return
        self.samples.append(
            (self.latest_base_T_ee.copy(), self.latest_camera_T_target.copy())
        )
        self.sample_metadata.append(dict(self.latest_metadata))
        self.solution = None
        self.validation_results = []
        self.save_samples()
        self.get_logger().info(f"Captured sample {len(self.samples)}")

    def save_samples(self):
        payload = {"mode": self.mode, "base_frame": self.base_frame,
            "ee_frame": self.ee_frame, "camera_frame": self.camera_frame,
            "opencv_version": cv2.__version__, "image_size": self.image_size,
            "camera_matrix": self.camera_matrix.tolist(), "distortion": self.distortion.tolist(),
            "board": {k: self.get_parameter(k).value for k in
                ("dictionary", "squares_x", "squares_y", "square_length_m", "marker_length_m")},
            "samples": [{"base_T_ee": B.tolist(), "camera_T_target": C.tolist(), **meta}
                        for (B, C), meta in zip(self.samples, self.sample_metadata)]}
        self.samples_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.samples_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.samples_file)

    def validate_current(self):
        if self.solution is None:
            self.get_logger().warning("Press S to solve first; capture/undo invalidates the solution")
            return
        if not self.ready():
            return
        B, C = self.latest_base_T_ee, self.latest_camera_T_target
        invariant = (B if self.mode == "eye_in_hand" else np.linalg.inv(B)) @ self.solution @ C
        position = float(np.linalg.norm(invariant[:3, 3] - self.reference[:3, 3]))
        angle = rotation_angle_deg(self.reference[:3, :3].T @ invariant[:3, :3])
        item = {"translation_error_m": position, "rotation_error_deg": angle,
                "base_T_ee": B.tolist(), "camera_T_target": C.tolist(), **self.latest_metadata}
        self.validation_results.append(item)
        output = json.loads(self.output_file.read_text(encoding="utf-8"))
        output["held_out_validation"] = self.validation_results
        self.output_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
        self.get_logger().info(f"Held-out check {len(self.validation_results)}: "
                               f"{position*1000:.2f} mm / {angle:.3f} deg; not used in fit")

    def solve_one(self, method_name: str) -> Tuple[np.ndarray, Dict[str, float]]:
        base_T_ee = [pair[0] for pair in self.samples]
        check_excitation(base_T_ee)
        camera_T_target = [pair[1] for pair in self.samples]
        robot_input = (
            base_T_ee
            if self.mode == "eye_in_hand"
            else [np.linalg.inv(T) for T in base_T_ee]
        )
        R_robot = [T[:3, :3] for T in robot_input]
        t_robot = [T[:3, 3].reshape(3, 1) for T in robot_input]
        R_target = [T[:3, :3] for T in camera_T_target]
        t_target = [T[:3, 3].reshape(3, 1) for T in camera_T_target]
        R_out, t_out = cv2.calibrateHandEye(
            R_robot,
            t_robot,
            R_target,
            t_target,
            method=METHODS[method_name],
        )
        result = rt_to_matrix(R_out, t_out)
        if (not np.all(np.isfinite(result)) or
                not np.allclose(R_out.T @ R_out, np.eye(3), atol=1e-5) or
                not np.isclose(np.linalg.det(R_out), 1., atol=1e-5)):
            raise RuntimeError(f"{method_name} produced NaN/Inf; collect more diverse poses")

        if self.mode == "eye_in_hand":
            # The fixed board pose base_T_target should be identical for every sample.
            invariants = [B @ result @ C for B, C in zip(base_T_ee, camera_T_target)]
        else:
            # The board is fixed to the EE, so ee_T_target should be identical.
            invariants = [
                np.linalg.inv(B) @ result @ C
                for B, C in zip(base_T_ee, camera_T_target)
            ]
        return result, residuals(invariants)

    def solve_and_save(self) -> None:
        if len(self.samples) < self.minimum_samples:
            self.get_logger().warning(
                f"Need at least {self.minimum_samples} samples; currently {len(self.samples)}"
            )
            return

        comparisons: Dict[str, Dict[str, float]] = {}
        results: Dict[str, np.ndarray] = {}
        for name in METHODS:
            try:
                result, error = self.solve_one(name)
                results[name] = result
                comparisons[name] = error
                self.get_logger().info(
                    f"{name:10s}: translation RMS={error['translation_rms_m'] * 1000.0:.2f} mm, "
                    f"rotation RMS={error['rotation_rms_deg']:.3f} deg"
                )
            except (cv2.error, RuntimeError, np.linalg.LinAlgError) as exc:
                self.get_logger().warning(f"Solver {name} failed: {exc}")

        if self.method not in results:
            self.get_logger().error(f"Selected solver {self.method!r} failed; nothing saved")
            return

        T = results[self.method]
        self.solution = T
        self.reference = mean_transform([
            (B if self.mode == "eye_in_hand" else np.linalg.inv(B)) @ T @ C
            for B, C in self.samples])
        self.validation_results = []
        q = rotation_to_quaternion(T[:3, :3])
        parent = self.ee_frame if self.mode == "eye_in_hand" else self.base_frame
        child = self.camera_frame or "camera_optical_frame"
        output = {
            "mode": self.mode,
            "solver": self.method,
            "sample_count": len(self.samples),
            "transform": {
                "parent_frame": parent,
                "child_frame": child,
                "translation_m": T[:3, 3].tolist(),
                "quaternion_xyzw": q.tolist(),
                "matrix_row_major": T.tolist(),
            },
            "validation": comparisons[self.method],
            "solver_comparison": comparisons,
            "reference_invariant": self.reference.tolist(),
            "held_out_validation": [],
            "sample_file": str(self.samples_file.resolve()),
            "notes": (
                "For eye_in_hand this is ee_T_camera. "
                "For eye_to_hand this is base_T_camera."
            ),
        }
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        self.output_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
        self.get_logger().info(f"Saved calibration to {self.output_file.resolve()}")
        self.get_logger().info(
            "Static TF values: "
            f"xyz={T[:3, 3].tolist()} qxyzw={q.tolist()} "
            f"parent={parent} child={child}"
        )

    def gui_timer(self) -> None:
        if self.headless:
            return
        if self.latest_display is not None:
            cv2.imshow("FR3 OpenCV hand-eye calibration", self.latest_display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("c"), ord(" ")):
            self.capture()
        elif key == ord("u"):
            if self.samples:
                self.samples.pop()
                self.sample_metadata.pop()
                self.solution = None
                self.validation_results = []
                self.save_samples()
                self.get_logger().info(f"Removed last sample; {len(self.samples)} remain")
        elif key == ord("s"):
            self.solve_and_save()
        elif key == ord("v"):
            self.validate_current()
        elif key in (ord("q"), 27):
            rclpy.shutdown()


def main(args=None) -> None:
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV ArUco module missing; install an OpenCV contrib build")
    rclpy.init(args=args)
    node = HandEyeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if not node.headless:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
