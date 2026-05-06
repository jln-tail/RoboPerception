# RoboPerception

RoboPerception is an RGB-D tabletop perception pipeline for robotic manipulation experiments on YCB-V objects.

The project currently supports:

- BOP-format YCB-V to YOLO detection dataset conversion
- YOLO detector training and evaluation
- RGB-D detection demo with 3D object anchors
- ByteTrack object tracking through Ultralytics
- SAM2 fallback segmentation for invalid bbox-center depth
- ONNX and TensorRT export/inference utilities

The project is still a research prototype. It estimates visible object position anchors, not full 6D object pose or grasp points.

## Pipeline

Current runtime flow:

```text
RGB frame
  -> YOLO detector
  -> ByteTrack tracker
  -> bbox-center RGB-D projection
  -> optional SAM2 fallback when bbox-center depth is invalid
  -> visualization + JSON output
```

The default 3D position uses the bbox center depth because it is fast and stable when the depth pixel is valid. If that depth is invalid, SAM2 is run only for the affected object and the visible mask depth is used as fallback.

JSON output records the source of each 3D estimate:

```text
position_source = "bbox"
position_source = "sam_fallback"
position_source = null
```

## Repository Layout

```text
calibration/       camera calibration helpers
configs/           dataset, pipeline, training, and deployment configs
data/              YCB-V download and label conversion scripts
detection/         YOLO detector wrapper and experiment training runner
deploy/            ONNX and TensorRT deployment utilities
docs/              interview/project explanation notes
localization/      RGB-D projection and point cloud helpers
pipeline/          end-to-end perception demo runner
segmentation/      SAM2 box-prompt segmentor
tracking/          ByteTrack wrapper
tools/             analysis utilities
```

Large data, checkpoints, training runs, and generated outputs are intentionally excluded from git.

## Environment

This project is developed with Python 3.10 in a GPU environment.

Core Python dependencies are listed in:

```text
requirements.txt
```

SAM2 is expected locally under:

```text
external/sam2/
```

The default SAM2 checkpoint path is:

```text
external/sam2/checkpoints/sam2.1_hiera_large.pt
```

TensorRT deployment requires a working TensorRT Python installation. `trtexec` is optional; the build script falls back to the TensorRT Python API when `trtexec` is not available.

## Data Preparation

Download YCB-V data:

```powershell
python data\download.py --preset train-yolo
```

Convert BOP YCB-V scenes to YOLO format:

```powershell
python data\convert_labels.py --ycb-root data\ycb-video --output data\ycb-video
```

The conversion keeps official real test scenes separate:

```text
ycbv_train_pbr -> train / val
ycbv_test_all  -> test
```

Expected YOLO layout:

```text
data/ycb-video/images/train
data/ycb-video/images/val
data/ycb-video/images/test
data/ycb-video/labels/train
data/ycb-video/labels/val
data/ycb-video/labels/test
```

## Training

The simplest training path uses the Ultralytics CLI:

```powershell
yolo detect train model=yolo11s.pt data=configs/ycb_dataset.yaml epochs=100 batch=4 imgsz=640 device=0 workers=2 patience=20 amp=True save_period=2 project=runs/detect name=ycbv_yolo11s_pbr
```

The resulting detector is expected at:

```text
runs/detect/ycbv_yolo11s_pbr/weights/best.pt
```

`detection/train.py` is an optional experiment runner for cross-model comparison. It is not required for normal pipeline inference.

## Evaluation

Validation on the synthetic/PBR split and real YCB-V test performance can differ significantly because of the sim-to-real gap.

Example real-test validation command:

```powershell
yolo detect val model=runs/detect/ycbv_yolo11s_pbr/weights/best.pt data=configs/ycb_dataset.yaml split=test imgsz=640 batch=4 device=0 project=runs/detect name=ycbv_yolo11s_pbr_test
```

## Running The Pipeline

Default settings are managed in:

```text
configs/pipeline.yaml
```

Run with config defaults:

```powershell
python pipeline\run_pipeline.py
```

Run a specific YCB-V test scene:

```powershell
python pipeline\run_pipeline.py --rgb-dir data\ycb-video\ycbv_test_all\test\000049\rgb --depth-dir data\ycb-video\ycbv_test_all\test\000049\depth --output-dir outputs\fallback_000049_50 --max-frames 50 --save-json
```

Useful options:

```text
--mode detect|track
--detector-backend pytorch|tensorrt
--conf 0.35
--use-sam / --no-use-sam
--sam-model tiny|small|base_plus|large
--max-frames 50
--save-json / --no-save-json
```

TensorRT detector backend is currently supported in `mode=detect`. `mode=track` still uses the Ultralytics tracking path.

Output includes visualized `.jpg` frames and optional per-frame `.json` results.

## Depth Stability Analysis

The project can compare bbox-center depth against SAM-mask visible depth over tracked objects:

```powershell
python tools\depth_stability.py --json-dir outputs\fallback_000049_50 --min-frames 5 --csv outputs\fallback_000049_50\depth_stability.csv
```

Key columns:

```text
bbox_std_z
visible_std_z
delta = visible_std_z - bbox_std_z
```

Negative `delta` means the SAM visible-mask depth is more stable. Positive `delta` means bbox-center depth is more stable.

## ONNX And TensorRT

Export YOLO to ONNX:

```powershell
python deploy\export_onnx.py --config configs\deploy.yaml --verify-image data\ycb-video\ycbv_test_all\test\000048\rgb\000001.png
```

Build TensorRT engine:

```powershell
python deploy\build_engine.py --config configs\deploy.yaml
```

Run TensorRT inference:

```powershell
python deploy\trt_inference.py --engine models\yolo\ycbv_yolo11s_pbr.engine --image data\ycb-video\ycbv_test_all\test\000048\rgb\000001.png --output outputs\trt_000001.jpg --benchmark 50
```

Run the pipeline with the TensorRT detector backend:

```powershell
python pipeline\run_pipeline.py --mode detect --detector-backend tensorrt --use-sam --sam-model base_plus --max-frames 50 --output-dir outputs\pipeline_trt_bplus_50 --save-json
```

## Current Limitations

- The detector is mainly trained on synthetic PBR data, so real-scene performance is limited by the sim-to-real gap.
- The 3D output is a visible object anchor, not full 6D pose.
- SAM2 large is too slow to run on every object in every frame, so it is used as fallback.
- TensorRT detector backend currently supports detection mode; tracking still uses the Ultralytics tracking path.
