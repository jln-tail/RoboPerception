import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAM_MODEL_PRESETS = {
    "tiny": {
        "checkpoint": "external/sam2/checkpoints/sam2.1_hiera_tiny.pt",
        "config": "configs/sam2.1/sam2.1_hiera_t.yaml",
    },
    "small": {
        "checkpoint": "external/sam2/checkpoints/sam2.1_hiera_small.pt",
        "config": "configs/sam2.1/sam2.1_hiera_s.yaml",
    },
    "base_plus": {
        "checkpoint": "external/sam2/checkpoints/sam2.1_hiera_base_plus.pt",
        "config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    },
    "large": {
        "checkpoint": "external/sam2/checkpoints/sam2.1_hiera_large.pt",
        "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
    },
}

SAM_MODEL_ALIASES = {
    "bplus": "base_plus",
    "base": "base_plus",
    "base-plus": "base_plus",
}

from detection.detector import TensorRTYOLODetector, YOLODetector
from localization.projection import PixelTo3D
from pipeline.visualize import draw_results
from segmentation import SAM2Segmentor
from tracking.tracker import ObjectTracker


class PerceptionPipeline:
    def __init__(
        self,
        yolo_weights: str,
        camera_config: str,
        device: str | int | None = None,
        mode: str = "detect",
        tracker_config: str = "bytetrack.yaml",
        conf: float = 0.35,
        detector_backend: str = "pytorch",
        trt_engine: str = "models/yolo/ycbv_yolo11s_pbr.engine",
        trt_imgsz: int = 640,
        trt_iou: float = 0.45,
        class_names_config: str = "configs/ycb_dataset.yaml",
        use_sam: bool = False,
        sam_checkpoint: str = "external/sam2/checkpoints/sam2.1_hiera_large.pt",
        sam_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    ):
        self.mode = mode
        self.conf = conf
        self.projector = PixelTo3D(camera_config)
        self.detector = None
        self.tracker = None
        self.segmentor = None
        self.use_sam = use_sam
        self.sam_checkpoint = sam_checkpoint
        self.sam_config = sam_config
        self.sam_device = sam_device_from(device)

        if mode == "detect":
            self.detector = create_detector(
                detector_backend,
                yolo_weights,
                trt_engine,
                class_names_config,
                device=device,
                trt_imgsz=trt_imgsz,
                trt_iou=trt_iou,
            )
        elif mode == "track":
            if detector_backend != "pytorch":
                raise ValueError("TensorRT detector backend is currently supported only with mode=detect")
            self.tracker = ObjectTracker(yolo_weights, tracker_config=tracker_config, device=device)
        else:
            raise ValueError(f"unsupported mode: {mode}")

    def process_frame(self, rgb: np.ndarray, depth: np.ndarray) -> list[dict]:
        if self.mode == "track":
            return self.process_tracked_frame(rgb, depth)
        return self.process_detected_frame(rgb, depth)

    def process_detected_frame(self, rgb: np.ndarray, depth: np.ndarray) -> list[dict]:
        results = []
        detections = self.detector.predict(rgb, conf=self.conf)
        for det in detections:
            bbox_center = self.projector.get_object_center_3d(depth, det.bbox)
            results.append(
                {
                    "class_name": det.class_name,
                    "class_id": det.class_id,
                    "bbox": det.bbox,
                    "confidence": det.confidence,
                    "position_3d": bbox_center,
                    "position_source": "bbox" if is_valid_3d(bbox_center) else None,
                    "bbox_center_3d": bbox_center,
                    "visible_center_3d": None,
                    "track_id": None,
                    "mask": None,
                }
            )
        self.add_masks(rgb, depth, results)
        return results

    def process_tracked_frame(self, rgb: np.ndarray, depth: np.ndarray) -> list[dict]:
        results = []
        tracked_objects = self.tracker.update(rgb, conf=self.conf)
        for obj in tracked_objects:
            bbox_center = self.projector.get_object_center_3d(depth, obj.bbox)
            results.append(
                {
                    "class_name": obj.class_name,
                    "class_id": obj.class_id,
                    "bbox": obj.bbox,
                    "confidence": obj.confidence,
                    "position_3d": bbox_center,
                    "position_source": "bbox" if is_valid_3d(bbox_center) else None,
                    "bbox_center_3d": bbox_center,
                    "visible_center_3d": None,
                    "track_id": obj.track_id,
                    "mask": None,
                }
            )
        self.add_masks(rgb, depth, results)
        return results

    def add_masks(self, rgb: np.ndarray, depth: np.ndarray, results: list[dict]):
        if not self.use_sam or not results:
            return

        fallback_results = [result for result in results if not is_valid_3d(result.get("bbox_center_3d"))]
        if not fallback_results:
            return

        self.load_segmentor()
        segments = self.segmentor.predict(rgb, fallback_results)
        for result, segment in zip(fallback_results, segments):
            result["mask"] = segment.mask
            result["mask_score"] = segment.score
            visible_center = self.projector.get_visible_center_3d(depth, segment.mask)
            result["visible_center_3d"] = visible_center
            if is_valid_3d(visible_center):
                result["position_3d"] = visible_center
                result["position_source"] = "sam_fallback"

    def load_segmentor(self):
        if self.segmentor is not None:
            return

        checkpoint = Path(self.sam_checkpoint)
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        self.segmentor = SAM2Segmentor(
            str(checkpoint),
            model_cfg=self.sam_config,
            device=self.sam_device,
        )

    def process_directory(
        self,
        rgb_dir: str,
        depth_dir: str,
        output_dir: str,
        max_frames: int | None = None,
        save_json: bool = False,
    ):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        processed = 0
        for rgb_path in iter_images(rgb_dir):
            depth_path = Path(depth_dir) / f"{rgb_path.stem}.png"
            if not depth_path.is_file():
                continue

            rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if rgb is None or depth is None:
                continue
            if depth.ndim == 3:
                depth = depth[..., 0]

            results = self.process_frame(rgb, depth)
            vis = draw_results(rgb, results)
            cv2.imwrite(str(output_path / f"{rgb_path.stem}.jpg"), vis)
            if save_json:
                (output_path / f"{rgb_path.stem}.json").write_text(
                    json.dumps(results_for_json(results), indent=2),
                    encoding="utf-8",
                )
            processed += 1
            if max_frames is not None and processed >= max_frames:
                break


def iter_images(image_dir: str):
    root = Path(image_dir)
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        yield from sorted(root.glob(ext))


def sam_device_from(device: str | int | None) -> str:
    if device is None:
        return "cuda"
    text = str(device)
    if text.isdigit():
        return f"cuda:{text}"
    return text


def results_for_json(results: list[dict]) -> list[dict]:
    records = []
    for result in results:
        mask = result.get("mask")
        records.append(
            {
                "class_name": result["class_name"],
                "class_id": int(result["class_id"]),
                "confidence": float(result["confidence"]),
                "bbox": np.asarray(result["bbox"]).reshape(-1)[:4].tolist(),
                "track_id": result.get("track_id"),
                "position_3d": vector_for_json(result.get("position_3d")),
                "position_source": result.get("position_source"),
                "bbox_center_3d": vector_for_json(result.get("bbox_center_3d")),
                "visible_center_3d": vector_for_json(result.get("visible_center_3d")),
                "mask_score": result.get("mask_score"),
                "mask_area": int(np.count_nonzero(mask)) if mask is not None else 0,
            }
        )
    return records


def vector_for_json(value):
    if value is None:
        return None
    vector = np.asarray(value).reshape(-1)[:3]
    if len(vector) != 3 or not np.isfinite(vector).all():
        return None
    return vector.tolist()


def is_valid_3d(value) -> bool:
    if value is None:
        return False
    vector = np.asarray(value).reshape(-1)[:3]
    return len(vector) == 3 and np.isfinite(vector).all()


def load_config(path: str | None) -> dict:
    if path is None:
        return {}
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not config_path.is_file():
        return {}
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def setting(args, config: dict, name: str, default=None):
    value = getattr(args, name)
    if value is not None:
        return value
    return config.get(name, default)


def create_detector(
    backend: str,
    yolo_weights: str,
    trt_engine: str,
    class_names_config: str,
    device: str | int | None = None,
    trt_imgsz: int = 640,
    trt_iou: float = 0.45,
):
    backend = backend.lower()
    if backend == "pytorch":
        return YOLODetector(yolo_weights, device=device)
    if backend == "tensorrt":
        return TensorRTYOLODetector(
            str(resolve_path(trt_engine)),
            class_names=load_class_names(class_names_config),
            input_size=trt_imgsz,
            iou_thresh=trt_iou,
        )
    raise ValueError(f"unsupported detector backend: {backend}")


def load_class_names(path: str) -> dict[int, str]:
    with open(resolve_path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    names = data.get("names", data)
    return {int(key): str(value) for key, value in names.items()}


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return ROOT / resolved


def resolve_sam_settings(args, config: dict) -> tuple[str, str]:
    presets = SAM_MODEL_PRESETS | (config.get("sam_models") or {})
    model_name = normalize_sam_model(setting(args, config, "sam_model", "large"))
    if model_name not in presets:
        available = ", ".join(sorted(presets))
        raise ValueError(f"unknown SAM model '{model_name}'. Available models: {available}")

    preset = presets[model_name]
    checkpoint = setting(args, config, "sam_checkpoint", preset.get("checkpoint"))
    model_cfg = setting(args, config, "sam_config", preset.get("config") or preset.get("model_cfg"))
    if checkpoint is None or model_cfg is None:
        raise ValueError(f"SAM model '{model_name}' must define checkpoint and config")
    return checkpoint, model_cfg


def normalize_sam_model(name: str) -> str:
    normalized = str(name).strip().lower()
    return SAM_MODEL_ALIASES.get(normalized, normalized)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RGB-D perception pipeline")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--rgb-dir", default=None)
    parser.add_argument("--depth-dir", default=None)
    parser.add_argument("--yolo-weights", default=None)
    parser.add_argument("--camera-config", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--mode", choices=["detect", "track"], default=None)
    parser.add_argument("--tracker-config", default=None)
    parser.add_argument("--detector-backend", choices=["pytorch", "tensorrt"], default=None)
    parser.add_argument("--trt-engine", default=None)
    parser.add_argument("--trt-imgsz", type=int, default=None)
    parser.add_argument("--trt-iou", type=float, default=None)
    parser.add_argument("--class-names-config", default=None)
    parser.add_argument("--use-sam", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--sam-model", default=None)
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument("--sam-config", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--save-json", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    config = load_config(args.config)

    rgb_dir = setting(args, config, "rgb_dir")
    depth_dir = setting(args, config, "depth_dir")
    if rgb_dir is None or depth_dir is None:
        parser.error("rgb_dir and depth_dir must be set in config or passed as arguments")

    sam_checkpoint, sam_config = resolve_sam_settings(args, config)
    pipeline = PerceptionPipeline(
        setting(args, config, "yolo_weights", "runs/detect/ycbv_yolo11s_pbr/weights/best.pt"),
        setting(args, config, "camera_config", "configs/camera_params.yaml"),
        device=setting(args, config, "device"),
        mode=setting(args, config, "mode", "detect"),
        tracker_config=setting(args, config, "tracker_config", "bytetrack.yaml"),
        conf=setting(args, config, "conf", 0.35),
        detector_backend=setting(args, config, "detector_backend", "pytorch"),
        trt_engine=setting(args, config, "trt_engine", "models/yolo/ycbv_yolo11s_pbr.engine"),
        trt_imgsz=setting(args, config, "trt_imgsz", 640),
        trt_iou=setting(args, config, "trt_iou", 0.45),
        class_names_config=setting(args, config, "class_names_config", "configs/ycb_dataset.yaml"),
        use_sam=setting(args, config, "use_sam", False),
        sam_checkpoint=sam_checkpoint,
        sam_config=sam_config,
    )
    pipeline.process_directory(
        rgb_dir,
        depth_dir,
        setting(args, config, "output_dir", "outputs/pipeline_demo"),
        max_frames=setting(args, config, "max_frames"),
        save_json=setting(args, config, "save_json", False),
    )
