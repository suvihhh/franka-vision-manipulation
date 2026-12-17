"""Offline numerical regression checks; no robot or camera connection needed."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from sensor_msgs.msg import Image

from charuco_common import make_charuco_board, make_dictionary
from fr3_handeye_calibrate import (
    HandEyeNode, image_to_bgr, quaternion_to_rotation, rotation_to_quaternion,
    rt_to_matrix, check_excitation,
)


class CalibrationTests(unittest.TestCase):
    def test_quaternion_round_trip(self):
        rng = np.random.default_rng(42)
        rotations = [np.zeros(3), np.array([0., 0., np.pi/2]), np.array([np.pi, 0., 0.])]
        rotations += [rng.normal(size=3) for _ in range(100)]
        for v in rotations:
            R = cv2.Rodrigues(v)[0]
            q = rotation_to_quaternion(R)
            np.testing.assert_allclose(quaternion_to_rotation(*q), R, atol=1e-7)
        np.testing.assert_allclose(rotation_to_quaternion(cv2.Rodrigues(rotations[1])[0]),
                                   [0, 0, np.sqrt(.5), np.sqrt(.5)], atol=1e-8)

    def test_both_handeye_modes(self):
        rng = np.random.default_rng(7)
        def pose():
            return rt_to_matrix(cv2.Rodrigues(rng.normal(size=3)*.65)[0], rng.uniform(-.4, .4, 3))
        B = [pose() for _ in range(30)]
        X, Y = pose(), pose()
        for mode in ("eye_in_hand", "eye_to_hand"):
            C = [np.linalg.inv(X) @ (np.linalg.inv(b) if mode == "eye_in_hand" else b) @ Y for b in B]
            session = SimpleNamespace(samples=list(zip(B, C)), mode=mode)
            for method in ("park", "horaud", "andreff", "daniilidis"):
                estimate, errors = HandEyeNode.solve_one(session, method)
                np.testing.assert_allclose(estimate, X, atol=1e-6)
                self.assertLess(errors["translation_rms_m"], 1e-6)

    def test_degenerate_rotations_rejected(self):
        poses = [rt_to_matrix(cv2.Rodrigues(np.array([0., 0., a]))[0], [a, 0, 0])
                 for a in np.linspace(0, .8, 20)]
        with self.assertRaises(RuntimeError):
            check_excitation(poses)

    def test_image_encoding_padding(self):
        msg = Image(height=1, width=2, encoding="rgb8", step=8,
                    data=[255, 0, 0, 0, 255, 0, 99, 99])
        np.testing.assert_array_equal(image_to_bgr(msg), [[[0, 0, 255], [0, 255, 0]]])
        msg.encoding = "16UC1"
        with self.assertRaises(ValueError):
            image_to_bgr(msg)

    def test_zed_rectified_messages(self):
        from zed_image_publisher import make_messages, FRAME
        image, info = make_messages(np.zeros((3, 4, 4), dtype=np.uint8),
                                   1_700_000_000_123456789, 200., 201., 2., 1.5)
        self.assertEqual(image.header.frame_id, FRAME)
        self.assertEqual(image.header, info.header)
        self.assertEqual(image.header.stamp.sec, 1700000000)
        self.assertEqual(image.header.stamp.nanosec, 123456789)
        self.assertEqual(image_to_bgr(image).shape, (3, 4, 3))
        np.testing.assert_array_equal(info.d, np.zeros(5))
        np.testing.assert_allclose(np.asarray(info.k).reshape(3,3),
                                   [[200,0,2], [0,201,1.5], [0,0,1]])

    def test_direct_static_tf_command(self):
        import contextlib, io, shlex
        from print_static_tf import print_command
        R = cv2.Rodrigues(np.array([.1, -.3, .2]))[0]
        T = rt_to_matrix(R, [.1, -.2, .5])
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            print_command(T, "robot1_fr3_link0", "handeye_zed_left_optical_frame")
        tokens = shlex.split(stdout.getvalue().strip().splitlines()[-1])
        args = dict(zip(tokens[4::2], tokens[5::2]))
        q = [float(args["--"+k]) for k in ("qx", "qy", "qz", "qw")]
        np.testing.assert_allclose(quaternion_to_rotation(*q), R, atol=1e-10)
        self.assertEqual(args['--child-frame-id'], 'handeye_zed_left_optical_frame')

    def test_render_detect_and_pnp(self):
        board = make_charuco_board(7, 5, .03, .022, make_dictionary("5X5_100"))
        raw = (board.generateImage((2220, 1620), marginSize=60) if
               hasattr(board, "generateImage") else board.draw((2220, 1620), marginSize=60))
        mock = SimpleNamespace(board=board, dictionary=make_dictionary("5X5_100"),
            charuco_detector=cv2.aruco.CharucoDetector(board) if hasattr(cv2.aruco, "CharucoDetector") else None,
            camera_matrix=np.array([[1500., 0, 1110], [0, 1500., 810], [0, 0, 1]]),
            distortion=np.zeros(5), get_parameter=lambda name: SimpleNamespace(value=1.0))
        corners, ids, _, _ = HandEyeNode.detect_charuco(mock, raw)
        self.assertEqual(len(ids), 24)
        ok, rvec, tvec = HandEyeNode.estimate_target_pose(mock, corners, ids)
        self.assertTrue(ok)
        self.assertGreater(tvec[2, 0], 0)
        self.assertLess(mock.reprojection_px, .1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
