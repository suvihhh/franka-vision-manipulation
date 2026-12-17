# FR3 Hand-Eye Calibration

Interactive eye-to-hand calibration for a Franka FR3 arm with a fixed external ZED2i camera, written by Siwei Liu.

The calibration node never commands the robot. It detects a ChArUco board in the camera image, reads `base_T_ee` from ROS 2 TF, and stores a sample pair only when the user captures it and the robot has settled.

## Files

- `fr3_handeye_calibrate.py` — interactive calibration node: ChArUco detection, TF sampling, OpenCV hand-eye solvers (Tsai, Park, Horaud, Andreff, Daniilidis), validation pose check, JSON output.
- `charuco_common.py` — shared ChArUco board/dictionary definitions.
- `generate_charuco.py` — generate the calibration board image.
- `zed_image_publisher.py` — publish ZED2i images for the calibration workflow.
- `print_static_tf.py` — print the resulting static transform.
- `test_handeye.py` — test/check helper for calibration output.

## Controls

In the OpenCV window: `c` / SPACE capture a sample, `u` undo, `s` solve and save, `v` validate current pose without adding it to the fit, `q` / ESC quit.

## Notes

Calibration sample data and lab-specific results are not included in this public portfolio. Run only with the robot in a safe state and check frame conventions before using any resulting transform for motion.
