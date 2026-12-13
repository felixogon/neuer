# Perception benchmark: code

Tools to record, label and evaluate ball-detection methods on webcam video. Methods: OpenCV colour thresholding, Ultralytics YOLO, SAM 2 and EfficientTAM. Report: [`docs/perception-benchmark.md`](../docs/perception-benchmark.md).

## Installation (macOS, Apple Silicon)

```bash
cd perception
python3.12 -m venv .venv          # Python 3.10–3.12
source .venv/bin/activate
pip install -r requirements.txt
bash setup_models.sh              # SAM 2 + EfficientTAM code and weights (~0.5 GB)
```

The terminal needs camera access (System Settings → Privacy & Security → Camera). Center Stage should be off, since it changes the camera's field of view. If camera 0 is a Continuity Camera, use `--camera 1`.

## Workflow

```bash
# Camera calibration and colour thresholds
python scripts/make_checkerboard.py
python scripts/calibrate.py --square-mm <square size>       # -> configs/camera_macbook.yaml
python scripts/tune_color.py                                # -> configs/color_tennis.yaml

# Recording and labelling
python scripts/record.py --name still_2.4m --test distance --distance 2.4 --pattern still
python scripts/record.py --name lr_fast --test motion --pattern left-right --motion fast --distance 1.2
python scripts/label.py data/clips/still_2.4m --every 5

# Evaluation
python scripts/benchmark.py                                 # all clips × all methods -> results/raw/
python scripts/summarize.py                                 # -> results/RESULTS.md and plots
python scripts/render.py data/clips/shake --gif --crop      # overlay video / GIF

# YOLO confidence-threshold sensitivity (separate output folder)
python scripts/benchmark.py --methods yolo26n yolo26n@1280 --yolo-conf 0.01 --out results/threshold_sweep/raw
python scripts/threshold_sweep.py

# Live view of the per-frame detectors
python scripts/live_demo.py --methods color yolo26n
```

`scripts/make_synthetic_clip.py` generates a clip with exact ground truth for testing the evaluation code.

## Layout

```
neuer_perception/
  camera.py        webcam access
  clip.py          recorded clip: frames, timestamps, conditions, labels
  geometry.py      intrinsics, depth from apparent size, back-projection
  metrics.py       recall, precision, 3D error, latency, miss streaks
  methods/
    base.py        common interface and timing
    color.py       HSV threshold + circle fit
    yolo.py        Ultralytics YOLO, COCO "sports ball" class
    sam_family.py  SAM 2 / EfficientTAM video predictors (box prompt)
scripts/           calibrate, tune, record, label, benchmark, summarize, render, live demo
configs/           camera calibration, colour thresholds
data/clips/        clip metadata, timestamps and labels (frames are not committed)
results/           per-frame predictions, RESULTS.md, plots, GIFs
```

## Adding a method

Subclass `FrameDetector`, implement `detect(frame_bgr) -> list[Detection]` (best first), and register a name in `methods/__init__.py`. Timing, scoring, tables and plots then include it automatically.

## Notes

- All methods run on MPS. `benchmark.py` sets `PYTORCH_ENABLE_MPS_FALLBACK=1`; `--device cpu` is available if a model fails on MPS.
- `sam2.1-tiny` takes ~1 s per frame on an M1 Pro and `efficienttam-ti-512` ~0.1 s. Most of SAM 2's time is spent in memory attention, which is the part EfficientTAM makes cheaper.
- SAM 2 and EfficientTAM load a whole clip into memory before tracking; clips of 5–10 s work well.
- EfficientTAM's installation pins older versions of `pandas`, `pillow` and `imageio`; the code works with them.
- The "post-processing step" warning from SAM 2 at start-up refers to an optional CUDA extension and can be ignored.
