<div align="center">
<h1>Neuer</h1>
<p><b>A humanoid goalkeeper that sees shots with its own head camera and blocks them</b></p>

Felix Ogon · AMBER Lab, Caltech (Prof. Aaron D. Ames)
</div>

---

## Overview

Most humanoid ball experiments rely on an external **motion capture system** to tell the robot where the ball is. 

**Neuer** is a goalkeeper for the Unitree G1 that does it alone: the robot **sees a shot coming with its own head camera**, predicts where the ball will cross the goal line, and moves to block it. No external sensors.

Blocking shots is the first step. Catching and throwing come next.

## Approach

```
Head RGB-D camera
      │
      ▼
1. Camera calibration ─── intrinsics + camera-to-head extrinsics (OpenCV)
      │
      ▼
2. Ball detection ─────── color thresholding → learned detector on NVIDIA Jetson
      │
      ▼
3. 3D tracking ────────── depth + head-motion compensation (robot head pose)
      │
      ▼
4. Shot prediction ────── Kalman filter → predicted crossing point and time
      │
      ▼
5. Save policy ────────── RL policy trained in MuJoCo (MJlab) → joint targets → save
```

1. **Calibration.** Estimate the camera intrinsics and the transform from the camera to the robot's head, so detections are expressed in the robot's frame.
2. **Detection.** Start with a fast color-based detector as a baseline, then move to a learned detector running on the onboard Jetson.
3. **3D tracking.** Use depth to place the ball in 3D, and compensate for the robot's own head motion so the estimate stays stable while it moves.
4. **Prediction.** A Kalman filter tracks the ball and predicts where and when it will reach the goal. This becomes the target for the save.
5. **Save policy.** Train the policy in simulation with realistic perception noise and latency, so it tolerates the imperfect estimates a real camera produces, then deploy it on hardware.

## Results: perception benchmark (webcam)

Four ball-perception methods were compared on 21 hand-labelled webcam clips of a tennis ball covering distance, motion, lighting, occlusion, clutter and a second ball in view.

<p align="center"><img src="perception/results/videos/shake.gif" width="480" alt="Detections of each method on a shaken ball"></p>

| Method | Recall | Max reliable distance | Latency (median) | ≈ FPS |
|---|---|---|---|---|
| OpenCV colour | 92 % | ≥ 3.6 m | 2.3 ms | 439 |
| YOLO26n (pretrained) | 39 % | 0.6 m | 11.9 ms | 84 |
| EfficientTAM-Ti/512 (ground-truth prompt) | 100 % | ≥ 3.6 m | 101 ms | 10 |
| SAM 2.1-tiny (ground-truth prompt) | 100 % | ≥ 3.6 m | 995 ms | 1 |
| YOLO26n + SAM 2.1-tiny | 64 % | 0.6 m | 994 ms | 1 |

- Colour thresholding is the only real-time method with high recall on a fluorescent ball, but it cannot tell two same-coloured balls apart.
- Pretrained YOLO misses most hand-held tennis balls, even at a confidence threshold of 0.01, and needs fine-tuning.
- SAM 2 and EfficientTAM track the ball through occlusion and distractors once initialised, but are too slow for 30 Hz on a laptop.
- Lateral position error is 1.5–3 cm; depth estimated from the ball's apparent size has 13–19 cm of noise, so 3D tracking requires the depth camera.

Report: [docs/perception-benchmark.md](docs/perception-benchmark.md) · Tables: [perception/results/RESULTS.md](perception/results/RESULTS.md) · Code: [perception/](perception/)

## Hardware

The G1 needs a camera mount that stays stable during fast movements. I am designing a custom **head for the G1 in SolidWorks** with an integrated depth camera, using FEA to validate the parts.

## Evaluation

- **Metric:** save rate over repeated shots at increasing ball speeds.
- **Ground truth:** OptiTrack motion capture runs in parallel to measure perception error, but is never given to the policy.
- **Baseline:** the same policy driven by motion capture instead of the camera.

## Roadmap

**Blocking**
- [x] Perception benchmark on a webcam: colour, YOLO, SAM 2 and EfficientTAM ([report](docs/perception-benchmark.md))
- [x] Camera calibration pipeline (validated on a webcam, 0.17 px RMS)
- [ ] Head camera intrinsics and camera-to-head extrinsics
- [x] Color-based ball detection baseline (webcam)
- [ ] Fine-tuned learned detector (YOLO on labelled frames)
- [ ] Benchmark with a size-5 football
- [ ] 3D tracking with head-motion compensation, validated against OptiTrack
- [ ] Kalman filter shot prediction, including target association with multiple balls
- [ ] Learned detector on Jetson
- [ ] Save policy trained in simulation with perception noise and latency
- [ ] Custom camera head (SolidWorks, FEA)
- [ ] Hardware experiments on the G1

**Next**
- [ ] Catching the ball
- [ ] Throwing it back

## Acknowledgments

This project uses tools and methods from the AMBER Lab, including the humanoid training pipeline developed by Blake Werner and colleagues for [TaskNPoint](https://ilonadem.github.io/tasknpoint_website/).
