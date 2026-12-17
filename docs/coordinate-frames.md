# Coordinate frames

This project keeps frames explicit because pose feasibility and trajectory feasibility are different checks, and a correct-looking pose can still be unreachable or unsafe.

- **Robot base frame** — the Franka FR3 base frame.
- **Custom world frame** — rotated relative to the robot base frame; grasp and insertion targets are reasoned about in this frame before being transformed for execution.
- **Camera frame** — ZED2i in a fixed external, eye-to-hand setup, related to the robot/world frames through hand-eye calibration.
- **Object frame** — 6D pose estimated with FoundationPose and returned through the `get_object_pose` service (`vision_interfaces/srv/GetPose`). In the grasp task, the gripper opening direction is the end-effector Y-axis, perpendicular to the object's blue axis.
- **Hole frame (`hole_pose`)** — insertion orientation is defined relative to the hole pose, then combined with 6-D variable admittance control during insertion.

Author to add: exact axis directions, rotation convention and calibration procedure used in the lab setup.
