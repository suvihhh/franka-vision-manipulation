# System overview

1. **Perception** — ZED2i fixed external camera (eye-to-hand) feeds FoundationPose for 6D object pose estimation.
2. **Pose service** — object poses are exposed through `get_object_pose` (`vision_interfaces/srv/GetPose`) so control code consumes a defined interface instead of raw vision output.
3. **Pose generation** — grasp poses are generated from visually observed object axes; insertion orientation is generated relative to `hole_pose`.
4. **Feasibility checks** — workspace, collision and trajectory checks run before physical motion. A feasible pose does not by itself prove a feasible trajectory.
5. **Execution** — ROS 2 Humble + libfranka in C++ drives the Franka FR3 and Franka Hand; shaft-hole insertion uses 6-D variable admittance control, with data logging/plotting for tuning.
6. **Tooling** — Python for vision, data handling and visualisation; Eigen for transforms.
