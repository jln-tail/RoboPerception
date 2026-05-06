# RoboPerception Interview Notes

This note is for explaining the project in interviews. It focuses on engineering decisions, tradeoffs, and likely follow-up questions.

## 1. Project Pitch

RoboPerception is an RGB-D tabletop perception pipeline for robotic manipulation. The goal is to detect YCB-V objects, track them across frames, segment visible object regions, and estimate stable 3D object anchors from depth.

Current pipeline:

```text
RGB image
  -> YOLO detector
  -> ByteTrack tracker
  -> SAM2 box-prompt segmentation
  -> RGB-D projection
  -> visualized results + JSON output
```

The project is not claiming full 6D pose estimation yet. The current 3D output is an observed object position anchor, not a grasp point or CAD-model center.

## 2. Why This Project

For tabletop robotic manipulation, the robot first needs to know:

- what objects are present
- where they are in image space
- whether the object identity is stable across frames
- where the visible object surface is in 3D

YOLO gives fast object boxes. SAM2 refines the object support from a rectangle to a visible mask. RGB-D projection turns visible pixels into 3D points. Tracking keeps object identity stable across frames.

## 3. Dataset

The project uses BOP-format YCB-V data.

Current split:

- `ycbv_train_pbr` is used for training and validation
- `ycbv_test_all` is kept separate as the real benchmark split
- train: 38,000 images
- val: 12,000 images
- test: 20,738 images

The important design choice is that test scenes are not mixed into training or validation. This avoids accidentally benchmarking on data the detector has effectively seen.

## 4. Data Conversion

`data/convert_labels.py` converts BOP scene folders into YOLO detection format:

```text
images/{train,val,test}
labels/{train,val,test}
```

Each object instance uses its visible mask to produce a YOLO bounding box. This is more consistent than using raw object bounding boxes because heavy occlusion can make the full object box noisy for 2D detection.

Important fixes:

- scene names include source/split prefixes to avoid collisions between `train_pbr/000048` and `test/000048`
- missing or unreadable masks are skipped instead of crashing
- `ycbv_test_all` is kept as `test`, not mixed into training

## 5. YOLO Detector

The detector uses Ultralytics YOLO with the trained weight:

```text
runs/detect/ycbv_yolo11s_pbr/weights/best.pt
```

Why YOLO:

- fast enough for real-time perception
- easy training and validation loop
- direct ONNX export path
- TensorRT deployment is straightforward

Current real-test result is much worse than synthetic validation. This is expected because training is mainly on PBR synthetic images while `ycbv_test_all` is real RGB-D video. The issue is a sim-to-real gap, not necessarily a broken training loop.

Observed result:

- PBR validation is strong
- real test mAP is much lower
- some classes transfer well, while reflective, textureless, or visually ambiguous objects transfer poorly

How to improve:

- fine-tune on a small amount of real YCB-V training data
- add domain randomization
- tune confidence and NMS thresholds
- compare model sizes with the optional `detection/train.py` experiment runner

## 6. Why `detection/train.py` Exists

For a single production YOLO run, the Ultralytics CLI is enough:

```text
yolo detect train ...
```

`detection/train.py` is not required for the main pipeline. It exists as an experiment runner for cross-model comparison, for example comparing different YOLO model sizes under the same dataset and hyperparameters.

The detector wrapper should focus on inference, not training.

## 7. Tracking

Tracking uses Ultralytics `model.track()` with ByteTrack.

Why ByteTrack:

- it is already integrated with Ultralytics
- it is lightweight
- it does not require an extra ReID model
- it handles temporary low-confidence detections better than simple frame-by-frame detection

ByteTrack keeps high-confidence boxes first, then uses lower-confidence boxes for association. This can reduce ID switches, but it can also keep some low-confidence false positives. That is why the project raised the default pipeline confidence to `0.35`.

## 8. SAM2 Segmentation

SAM2 is used with YOLO boxes as prompts:

```text
YOLO bbox -> SAM2 box prompt -> visible object mask
```

SAM2 does not create new detections. It only segments objects that the detector/tracker already produced.

Why SAM2:

- no need to train a YCB-V segmentation model
- works well as a prompt-based segmentation module
- gives pixel-level visible object support
- useful for depth aggregation and future grasp/pose modules

The current SAM2 output is used for visualization and for depth stability experiments. It is intentionally not wired into TensorRT deployment yet.

## 9. RGB-D Projection

The basic projection equation is:

```text
z = depth_raw * depth_scale
x = (u - cx) * z / fx
y = (v - cy) * z / fy
```

The current camera intrinsics come from the YCB-V camera configuration:

```text
fx, fy, cx, cy, depth_scale
```

The original method used the center of the YOLO bbox:

```text
bbox center pixel -> single depth value -> 3D point
```

This is simple, but fragile. The center pixel may be a depth hole, background, an occluder, or another object.

## 10. Mask-Based 3D Anchor

The better method is:

```text
SAM mask pixels
  -> valid depth pixels
  -> 3D visible surface point cloud
  -> median 3D center
```

This point should be described as:

```text
visible_surface_center_3d
```

It is not the physical object center. RGB-D only sees the front visible surface, not the hidden back side of the object.

Why median instead of mean:

- mean is pulled by outliers
- median is robust if some mask pixels leak into background or noisy depth
- depth maps often contain holes and mixed pixels near object boundaries

This makes median a better first estimate for stable perception.

Important limitation:

- the median point can be inside the observed point distribution
- it is a stable object anchor, not a grasp contact point
- grasp planning needs additional surface geometry, normals, and collision checks

## 11. Depth Stability Experiment

The project includes `tools/depth_stability.py` to compare:

```text
bbox_center_3d.z
visible_center_3d.z
```

The test should be done per `track_id` across multiple frames.

Useful metrics:

- missing depth count
- number of valid frames
- standard deviation of z
- difference between visible-mask std and bbox-center std

Interpretation:

- lower `visible_std_z` means SAM-mask depth is more stable
- lower missing count means the method is less affected by single-pixel depth holes
- if bbox is more stable for some object, that object may have poor SAM masks or noisy depth

## 12. Configuration

Runtime settings are centralized in:

```text
configs/pipeline.yaml
```

This avoids scattering values like confidence threshold, mode, output folder, SAM checkpoint, and max frame count across command lines.

Command-line arguments can still override config values for quick experiments.

Example:

```text
python pipeline/run_pipeline.py --conf 0.4 --max-frames 50
```

## 13. ONNX and TensorRT

Deployment is intentionally kept separate from the main pipeline for now.

Current deployment path:

```text
YOLO .pt
  -> ONNX
  -> TensorRT engine
  -> Python or C++ TensorRT inference
```

Files:

- `deploy/export_onnx.py`
- `deploy/build_engine.py`
- `deploy/trt_inference.py`
- `deploy/yolo_runtime.py`
- `deploy/cpp/`

Why not integrate TensorRT into the pipeline immediately:

- first verify ONNX output correctness
- then verify TensorRT output correctness
- then compare speed and accuracy
- only then replace the detector backend in the full pipeline

This avoids debugging detector export, TensorRT runtime, SAM2, tracking, and RGB-D projection all at once.

## 14. Key Engineering Tradeoffs

YOLO vs two-stage detector:

- YOLO is faster and easier to deploy
- two-stage detectors may be stronger in some cases but are less convenient for real-time robotics

Synthetic training vs real benchmark:

- synthetic data is easy to scale
- real test performance suffers from domain gap
- fine-tuning on real images is the natural next step

Bbox depth vs mask depth:

- bbox center is simple and fast
- mask depth is more robust but depends on SAM quality and adds latency

ByteTrack vs detector-only:

- tracking stabilizes identity
- tracking can preserve low-confidence false positives
- confidence and track thresholds matter

TensorRT now vs later:

- TensorRT can improve detector latency
- full-system latency may still be dominated by SAM2
- optimize only after functional correctness is validated

## 15. Likely Interview Questions

### Q1. What problem does this project solve?

It builds a tabletop perception pipeline for robotic manipulation. Given RGB-D frames, it detects YCB-V objects, tracks them over time, segments visible object regions, and estimates 3D object anchors from depth.

### Q2. Why use YOLO?

YOLO is fast, mature, easy to train, and easy to export to ONNX/TensorRT. For robotics perception, latency matters, so YOLO is a practical first detector.

### Q3. Why is the real test result much lower than validation?

Validation is on synthetic PBR-style data, while the held-out test scenes are real camera images. The visual distribution changes: lighting, texture, sensor noise, reflections, and backgrounds are different. This is a sim-to-real gap.

### Q4. Why keep `ycbv_test_all` separate?

Because it is the benchmark split. If it is mixed into train or validation, the reported result no longer measures generalization to real test scenes.

### Q5. Why use SAM2 if YOLO already gives boxes?

A box includes background, occluders, and nearby objects. SAM2 gives the visible object region. That mask is useful for visualization and for aggregating depth only over pixels likely to belong to the object.

### Q6. Does SAM2 add new boxes?

No. SAM2 receives an existing box prompt and returns a mask. Any extra box comes from the detector or tracker, not SAM2.

### Q7. Why use the median depth of the mask?

Median is robust to outliers. If a few mask pixels include background or invalid depth, the median usually stays stable as long as most pixels are correct.

### Q8. Is the mask median point the object center?

Not exactly. It is the center of the visible surface points from the camera view. It is a stable perception anchor, not the true physical center and not a grasp contact point.

### Q9. How would you turn this into grasping?

First use the mask to crop the object point cloud. Then estimate surface geometry, candidate grasp poses, collision constraints, and gripper approach direction. The current 3D anchor is only a starting point.

### Q10. What does ByteTrack add?

ByteTrack assigns persistent IDs across frames. It uses high-confidence detections and also considers lower-confidence boxes for association, which helps maintain tracks through partial occlusion.

### Q11. What are the risks of ByteTrack?

It can preserve low-confidence false positives. That is why confidence thresholds and track thresholds must be tuned, and why invalid 3D positions can be used as a downstream filter.

### Q12. Why not use TensorRT immediately in the pipeline?

The detector export path should be validated separately first. Integrating TensorRT too early makes debugging harder because errors could come from export, preprocessing, postprocessing, tracking, SAM2, or projection.

### Q13. What is the deployment plan?

Export YOLO to ONNX, validate ONNX inference, build TensorRT engine, validate TensorRT inference, benchmark latency, and then add a detector backend abstraction so the pipeline can switch between Ultralytics and TensorRT.

### Q14. What would you improve next?

I would validate mask-based depth stability over multiple tracks, then switch the main `position_3d` to the visible-surface center if it is more stable. After that I would fine-tune on real YCB-V images to reduce the sim-to-real gap.

### Q15. What is the main limitation today?

The detector is trained mostly on synthetic data, so real-scene generalization is limited. Also, the 3D output is not full 6D pose and not a grasp point.

## 16. Good One-Minute Summary

This project builds an RGB-D perception stack for tabletop robotics. I convert BOP-format YCB-V data into YOLO format, train a YOLO detector, keep the official real test scenes separate for benchmarking, and then connect detection with ByteTrack, SAM2, and RGB-D projection. The key engineering point is that a bbox center depth is fragile, so I am validating SAM-mask-based visible surface depth as a more stable 3D anchor. Deployment is being prepared through ONNX and TensorRT, but kept separate from the main pipeline until correctness and speed are verified.
