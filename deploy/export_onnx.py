import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.yolo_runtime import parse_yolo_output, preprocess_image


def export_to_onnx(config_path: str, weights_path: str | None = None, output_path: str | None = None) -> Path:
    config = load_config(config_path).get("onnx", {})
    weights = resolve_path(weights_path or config.get("input_path", "runs/detect/ycbv_yolo11s_pbr/weights/best.pt"))
    output = resolve_path(output_path or config.get("output_path", "models/yolo/ycbv_yolo11s_pbr.onnx"))
    output.parent.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    export_args = {
        "format": "onnx",
        "imgsz": int(config.get("imgsz", 640)),
        "dynamic": bool(config.get("dynamic", True)),
        "simplify": bool(config.get("simplify", True)),
        "opset": int(config.get("opset", 17)),
        "half": bool(config.get("half", False)),
        "nms": bool(config.get("nms", False)),
    }
    if config.get("device") is not None:
        export_args["device"] = config["device"]
    exported = model.export(**export_args)

    exported_path = resolve_path(str(exported))
    if exported_path != output:
        shutil.move(str(exported_path), str(output))

    check_onnx(output)
    return output


def check_onnx(onnx_path: str | Path):
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)


def verify_onnx(
    onnx_path: str,
    image_path: str,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
) -> list[dict]:
    import onnxruntime as ort

    image = cv2.imread(str(resolve_path(image_path)), cv2.IMREAD_COLOR)
    input_tensor, meta = preprocess_image(image)
    session = ort.InferenceSession(str(resolve_path(onnx_path)), providers=ort_providers())
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    return parse_yolo_output(outputs[0], meta, conf_thresh=conf_thresh, iou_thresh=iou_thresh)


def ort_providers() -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_config(path: str) -> dict:
    with open(resolve_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return ROOT / resolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO weights to ONNX")
    parser.add_argument("--config", default="configs/deploy.yaml")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--verify-image", default=None)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    onnx_path = export_to_onnx(args.config, weights_path=args.weights, output_path=args.output)
    print(onnx_path)
    if args.verify_image:
        detections = verify_onnx(str(onnx_path), args.verify_image, conf_thresh=args.conf)
        print(f"detections: {len(detections)}")
        for detection in detections[:10]:
            print(detection)
