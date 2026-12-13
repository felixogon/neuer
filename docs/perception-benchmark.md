# Ball perception benchmark (webcam)

Comparison of four ball-perception methods on hand-labelled webcam video: a classical colour detector, a pretrained learned detector (YOLO), and two promptable video segmentation models (SAM 2 and EfficientTAM). The goal is to choose the detection stage of Neuer's perception pipeline and to measure the noise, dropout and latency that the downstream Kalman filter and policy training have to account for.

Code: [`perception/`](../perception) · Full tables: [`perception/results/RESULTS.md`](../perception/results/RESULTS.md)

## Setup

| | |
|---|---|
| Camera | MacBook Pro (M1 Pro) built-in camera, 1280×720 at 30 fps, Center Stage off |
| Calibration | Zhang's method, 20 checkerboard views: RMS reprojection error 0.17 px, fx = 951 px, horizontal FOV 68° |
| Ball | Tennis ball, 6.7 cm, held and moved by hand |
| Compute | Apple M1 Pro, PyTorch on MPS |
| Data | 21 clips of ~6 s (~180 frames each), 784 hand-labelled frames (every 5th frame; centre and radius) |

### Clips

| Condition | Clips | Description |
|---|---|---|
| Distance | `still_0.6m` … `still_3.6m` | Ball held still at 0.6, 1.2, 1.8, 2.4, 3.0 and 3.6 m (tape-measured) |
| Motion | `lr_slow`, `lr_fast`, `ud_slow`, `ud_fast`, `circles`, `shake` | Left–right, up–down, circular and shaking motion at 1.2 m |
| | `toward_away` | Ball carried from 3.0 m to 0.6 m and back |
| | `out_and_back` | Ball leaves the image and returns |
| Lighting | `dim_lr`, `dark_lr`, `dark_still` | One lamp; all lights off |
| Occlusion | `fingers_half` | About half the ball covered by fingers |
| | `behind_object` | Ball passes behind an object and reappears |
| Clutter | `clutter_lr` | Yellow and green objects in the background |
| Multiple balls | `two_balls` | One ball in each hand; the right-hand ball is labelled as the target |

## Methods

| Method | Type | Input needed |
|---|---|---|
| `opencv-color` | HSV threshold → morphology → contours → minimum enclosing circle, with a roundness filter | Colour range, tuned once in normal light and fixed for all clips |
| `yolo26n` | Ultralytics YOLO26-nano, pretrained on COCO, "sports ball" class, confidence threshold 0.15 | None |
| `yolo26n@1280` | Same model at 1280 px input instead of 640 px | None |
| `sam2.1-tiny` | SAM 2.1 (Hiera-T) video predictor | A box on the first frame |
| `efficienttam-ti-512` | EfficientTAM-Ti, 512×512 input | A box on the first frame |
| `yolo26n+sam2.1-tiny` | SAM 2.1 prompted with YOLO's first detection | None |

The colour method and YOLO are per-frame detectors. SAM 2 and EfficientTAM are trackers: they segment an object identified by a prompt and follow it using a memory of previous frames. Unless the name says otherwise, the trackers are prompted with the first labelled box, which makes their results an upper bound. `yolo26n+sam2.1-tiny` is the realistic detect-then-track configuration.

## Metrics

- **Hit:** the method's best detection lies within one ball radius (at least 5 px) of the labelled centre.
- **Recall:** hits / frames with a visible ball. **Dropout** = 1 − recall.
- **Precision:** hits / frames where the method reported a ball. A detection in the wrong place counts as both a miss and a false positive.
- **Max reliable distance:** farthest still clip such that every still clip up to it has ≥ 90 % recall.
- **3D position noise:** prediction and label are back-projected to 3D, each at the depth implied by its radius (Z = fx · D / 2r); σ is the per-axis standard deviation of the difference over all hits. Frames labelled as partly occluded are excluded, since the label is the estimated full ball while a method only sees the visible part.
- **Max miss streak:** longest run of consecutive missed labelled frames.
- **Latency:** compute time per frame (median and 95th percentile), excluding image loading.

## Results

| Method | Recall | Max reliable distance | Fast motion / shake | Half covered | Two balls: recall · false pos. | Latency median / p95 | ≈ FPS |
|---|---|---|---|---|---|---|---|
| `opencv-color` | 92 % | ≥ 3.6 m | 100 / 100 % | 0 % | 54 % · 17 | 2.3 / 2.7 ms | 439 |
| `yolo26n` | 39 % | 0.6 m | 49 / 33 % | 0 % | 73 % · 0 | 11.9 / 16.3 ms | 84 |
| `yolo26n@1280` | 45 % | 1.2 m | 49 / 17 % | 0 % | 35 % · 5 | 22.6 / 24.8 ms | 44 |
| `sam2.1-tiny` (GT prompt) | 100 % | ≥ 3.6 m | 100 / 100 % | 100 % | 100 % · 0 | 995 / 1005 ms | 1 |
| `efficienttam-ti-512` (GT prompt) | 100 % | ≥ 3.6 m | 100 / 100 % | 100 % | 100 % · 0 | 101 / 104 ms | 10 |
| `yolo26n+sam2.1-tiny` | 64 % | 0.6 m | 88 / 100 % | 0 % | 92 % · 0 | 994 / 1005 ms | 1 |

≥ 3.6 m: 100 % recall at the farthest distance recorded. Recall is the mean over clips with a visible ball. The two dark clips are excluded from recall (see Lighting).

![Recall vs distance](../perception/results/recall_vs_distance.png)

![Latency](../perception/results/latency.png)

### Distance

The colour method, SAM 2 and EfficientTAM found the ball in every frame of every still clip up to 3.6 m, where its radius is about 9 px. Pretrained YOLO is limited by confidence rather than distance: its "sports ball" score for a hand-held tennis ball lies between 0.09 and 0.39, around the 0.15 threshold, so it detects the ball in nearly all frames of some clips and none of others (`yolo26n`: 97 % at 0.6 m, 0 % at 1.2 and 1.8 m, 95 % at 2.4 m). A larger input size (1280 px) changes which clips pass but does not remove this effect.

### Motion

Lateral ball speeds measured from the labels: slow sweeps ~0.3–0.5 m/s, circles ~0.8 m/s, fast sweeps with a 90th percentile of 2.4–3.1 m/s and peaks around 4.5 m/s. For `shake`, a 30 fps track from the colour detector gives ~2 m/s median and 3.4 m/s at the 90th percentile; the every-5th-frame labels under-sample the oscillation. Within this range, motion did not reduce recall for the colour method or the trackers. Its effect appears as depth noise: motion blur enlarges the ball's apparent radius for every method (SAM 2 median radius 31.7 px in `shake`, against 26.5 px for the static ball at that distance).

### Occlusion

- **Fingers covering half the ball:** the colour method rejects the visible half-disc (fill ratio ~0.33, below its 0.45 roundness filter), and YOLO does not detect it. SAM 2 and EfficientTAM keep the ball and recover its full size (radius 26.7 px against 26.5 px expected).
- **Passing behind an object and leaving the image:** the colour method re-acquires the ball as soon as it is fully visible; its only misses are frames where the ball is half hidden on the way out or back. The trackers re-acquire with no missed frame and report nothing while the ball is hidden. YOLO's miss streaks are 6–12 labelled frames (1–2 s).

### Multiple balls

With two tennis balls in view, the colour method selects whichever blob scores higher in each frame and alternates between the balls (54 % recall, 17 false positives in 37 frames). The trackers stay on the prompted ball (100 %). Per-frame detection alone cannot identify the target among same-coloured objects; this requires temporal association, for example gating detections with the Kalman filter's prediction.

### Lighting

With the lights off, mean image brightness is 1.3 / 255 and the ball is not visible in any frame of `dark_lr` or `dark_still`; these clips are scored by false positives only, and no method reported any. The dim clip did not test low light: the camera's auto-exposure made it brighter than the normal-light clips (mean V 170 against 137–164), and no method did worse on it.

### Clutter

The background objects in `clutter_lr` were more orange than the ball and fell outside the colour detector's hue band, so no false positives occurred. The same-colour case is covered by `two_balls`.

### YOLO confidence threshold

To check whether YOLO's low recall is a threshold choice, both YOLO variants were re-run at 0.01 and re-scored across thresholds ([details](../perception/results/threshold_sweep/README.md)). This is a sensitivity analysis on the test clips, not a tuned setting; the main results keep 0.15.

| Threshold | `yolo26n` recall · precision | `yolo26n@1280` recall · precision |
|---|---|---|
| 0.5 | 15 % · 100 % | 15 % · 99 % |
| **0.15** | **39 % · 100 %** | **45 % · 98 %** |
| 0.05 | 54 % · 98 % | 55 % · 98 % |
| 0.01 | 63 % · 94 % | 65 % · 98 % |

Even at 0.01, YOLO detects only about two thirds of the visible-ball frames, and its max reliable distance does not change. On many frames the pretrained model produces no "sports ball" box for the held ball at all.

![YOLO precision-recall](../perception/results/threshold_sweep/pr_curve.png)

### Noise, dropout and latency

| Method | σX (m) | σY (m) | σZ (m) | Z bias, still ≥ 2.4 m (m) | Dropout, all / moving clips | Latency median / p95 (ms) |
|---|---|---|---|---|---|---|
| `opencv-color` | 0.014 | 0.017 | 0.147 | −0.03 | 8 % / 1 % | 2.3 / 2.7 |
| `yolo26n` | 0.020 | 0.028 | 0.125 | −0.18 | 61 % / 50 % | 11.9 / 16.3 |
| `yolo26n@1280` | 0.020 | 0.031 | 0.147 | −0.01 | 55 % / 56 % | 22.6 / 24.8 |
| `sam2.1-tiny` (GT prompt) | 0.021 | 0.029 | 0.183 | −0.44 | 0 % / 0 % | 995 / 1005 |
| `efficienttam-ti-512` (GT prompt) | 0.022 | 0.029 | 0.193 | −0.47 | 0 % / 0 % | 101 / 104 |
| `yolo26n+sam2.1-tiny` | 0.025 | 0.031 | 0.154 | −0.33 | 36 % / 11 % | 994 / 1005 |

- **Lateral noise (X, Y) is 1.5–3 cm** for all methods.
- **Depth noise (Z) is 13–19 cm**, roughly ten times larger, because monocular depth is derived from a radius of 10–25 px, where 1 px corresponds to 4–10 % of the distance. It is largest on moving clips. Part of it is label noise: on blurred frames the labelled radius is 2–4 px smaller than all methods' estimates, so σZ is an upper bound.
- **SAM-family masks are biased large at distance** (about 2 px), which places the ball up to ~0.45 m too close at 2.4–3.6 m. The colour method and YOLO show no such trend.
- YOLO's lower σZ reflects that it is only scored on frames where it is confident.
- The colour method's 8 % dropout comes almost entirely from `fingers_half`; on moving clips it is 1 %. Missed frames occur in runs (occlusion, image border), not independently.

Overlay videos: [`perception/results/videos/`](../perception/results/videos) (white dashed circle: label; coloured circles: methods).

## Implications for the pipeline

In the TaskNPoint deployment pipeline (Section 6), the ball state is estimated by a Kalman filter (position and velocity) from OptiTrack measurements at 120 Hz and propagated with a ballistic and bounce model; the paper attributes most hardware failures to imprecise ball-trajectory estimates. Replacing motion capture with a camera changes the filter's input as follows:

- **Rate.** 30 Hz instead of 120 Hz. Only the colour method (2.3 ms) and YOLO (12–23 ms) run within a 33 ms frame on this hardware. EfficientTAM reaches ~10 Hz and SAM 2 ~1 Hz.
- **Measurement noise.** For the colour method, R ≈ diag(0.014², 0.017², 0.15²) m². Differencing two 30 Hz depth estimates gives a velocity error of about √2 · 0.15 m / 0.033 s ≈ 6 m/s along the camera axis, the main direction of a shot. Monocular depth from apparent size therefore cannot provide a usable approach velocity; a depth sensor is required.
- **Dropout.** Isolated misses can be bridged by the filter's prediction step; runs of misses (occlusion, image border) and same-coloured distractors require gating.

On this data, the colour detector is the only real-time option for lateral position with a tennis ball. A fine-tuned detector combined with a tracker is the candidate for the robot, provided the tracker can run at a higher rate.

## Limitations

- **Camera.** A 30 fps webcam with rolling shutter and auto-exposure and no depth sensor, not the robot's head camera. Latencies are from an M1 Pro, not the Jetson.
- **Ball.** A fluorescent tennis ball favours the colour detector; a white and black football is expected to defeat it.
- **Motion.** Hand-held motion up to ~4.5 m/s with a hand always in contact, against ~20 m/s for a shot.
- **Tracker initialisation.** The SAM-family rows use a ground-truth first box. The prompt frame is also scored (1 of ~36 labelled frames per clip).
- **Labels.** Manual clicks on every 5th frame, with ~1–2 px of noise on centre and radius and more on blurred frames.
- **Sample size.** One clip per condition, one person, one room. The clutter objects did not match the ball's hue, and auto-exposure cancelled the dim setting.

## Next steps

1. **Fine-tune YOLO** on the labelled frames, with train and test sets split by clip, since frames within a clip are near-duplicates.
2. **Measure depth directly** with the RGB-D head camera and keep image-based detection for lateral position.
3. **Combine a fast detector with a tracker:** a per-frame detector at camera rate for the Kalman filter's updates, and EfficientTAM at ~10 Hz to maintain the target's identity through occlusion and distractors.
4. **Repeat the key conditions with a size-5 football.**

## Reproduction

Installation, recording, labelling and evaluation commands: [`perception/README.md`](../perception/README.md).
