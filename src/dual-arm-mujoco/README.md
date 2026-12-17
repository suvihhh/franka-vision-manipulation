# Dual-Arm MuJoCo Simulation

Ongoing research simulation by Siwei Liu on dual-arm active vision and compliant assembly.

![Dual-arm MuJoCo simulation](dual-arm-mujoco.png)

Two Panda arms work around a central fixture in MuJoCo: one arm handles the assembly task while the other carries a wrist camera, alongside a fixed main camera. The simulation studies how the observing arm can keep the assembly features in view when the working arm would otherwise occlude them, and how insertion should become more compliant as visual information degrades near contact.

## Status

- Simulation milestones M1–M6.1 completed, covering occlusion-aware viewpoint handling, dual-camera observation, compliant insertion, robustness checks and a full grasp-to-insertion sequence.
- Currently transitioning the validated simulation behaviour toward the real Franka FR3 setup.

## Note

This is a concise portfolio summary. The underlying research is being prepared for publication, so code, formulations and experimental data are intentionally not included here yet.
