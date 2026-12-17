# Franka Vision-Guided Manipulation

Vision-guided grasping and shaft-hole insertion on a Franka FR3 arm, using a fixed external ZED2i camera and FoundationPose for 6D object pose estimation.

![Dual-arm MuJoCo simulation](src/dual-arm-mujoco/dual-arm-mujoco.png)

**Demo video:** [Franka FR3 manipulation demo](media/franka-demo.mp4)

## What I built

- ROS 2 Humble + libfranka control in C++, vision and data tools in Python.
- Eye-to-hand hand-eye calibration with a fixed external ZED2i camera.
- Object poses exposed through a ROS 2 service: `get_object_pose` (`vision_interfaces/srv/GetPose`).
- Grasp pose generation from visually observed object axes; gripper opening along the end-effector Y-axis, perpendicular to the object's blue axis in the grasp task.
- Shaft-hole insertion orientation relative to `hole_pose`, with 6-D variable admittance control.
- Explicit coordinate-frame definitions, and trajectory, collision and workspace feasibility checks before physical motion.

## System overview

```text
ZED2i (fixed, eye-to-hand)
  -> FoundationPose 6D pose estimation
  -> hand-eye calibration / coordinate transforms
  -> grasp or insertion pose generation
  -> feasibility checks (workspace, collision, trajectory)
  -> libfranka / Franka Hand execution
```

## Code samples

- [src/handeye/](src/handeye/) — interactive FR3 eye-to-hand calibration: ChArUco detection, ROS 2 TF sampling, OpenCV hand-eye solvers, validation pose check. The calibration node never commands the robot.
- [src/dual-arm-mujoco/](src/dual-arm-mujoco/) — concise summary of my ongoing dual-arm MuJoCo research simulation on active vision and compliant assembly (simulation milestones M1–M6.1 completed; code and data withheld pending publication).

## Coordinate frames

See [docs/coordinate-frames.md](docs/coordinate-frames.md). In short: a custom world frame rotated relative to the robot base frame, a fixed external camera in an eye-to-hand setup, and object/hole poses expressed relative to that world frame before grasp or insertion poses are generated.

## Tech stack

ROS 2 Humble, libfranka, Franka Hand, ZED2i, FoundationPose, Eigen, C++, Python, OpenCV

## Repository structure

```text
.
├── README.md
├── docs/    # system overview and coordinate-frame notes
├── src/handeye/  # FR3 hand-eye calibration code authored by Siwei Liu
└── media/   # Franka demo video
```

## How to run

This project requires a Franka FR3 arm, Franka Hand and ZED2i camera. It is not a one-click demo, and physical motion should remain disabled until trajectory, collision and workspace checks pass.

Workspace and package used in development: `~/franka_vision_ws`, package `robot_control`.

```bash
colcon build --packages-select robot_control
source install/setup.bash
# then run the author's launch / test nodes for the specific task
```

## My role

Undergraduate research project at Harbin Institute of Technology, Feb 2025 – present, part-time. I work on robotic-arm control, coordinate transforms, grasp/insertion pose generation and admittance control, with Python for vision, data and visualisation.

## Author

Siwei Liu (Suvi), Harbin Institute of Technology, Harbin, China. Please contact by email.
