import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.yolo_runtime import LetterboxMeta, parse_yolo_output, preprocess_image


class TRTDetector:
    def __init__(
        self,
        engine_path: str,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        input_size: int = 640,
        class_names: dict[int, str] | None = None,
    ):
        import tensorrt as trt
        import torch

        self.trt = trt
        self.torch = torch
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_size = input_size
        self.class_names = class_names
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.device = torch.device("cuda")
        self.stream = torch.cuda.Stream(device=self.device)

        with open(resolve_path(engine_path), "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.io = self.inspect_io()

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        input_tensor, meta = preprocess_image(image, self.input_size)
        self.meta = meta
        return input_tensor

    def predict(self, image: np.ndarray) -> list[dict]:
        input_tensor = self.preprocess(image)
        outputs = self.infer(input_tensor)
        return self.postprocess(outputs[0], image.shape[:2])

    def infer(self, input_tensor: np.ndarray) -> list[np.ndarray]:
        if not self.has_tensor_api():
            raise RuntimeError("TensorRT binding API inference requires PyCUDA; rebuild with TensorRT 10 or newer")
        return self.infer_tensor_api(input_tensor)

    def infer_tensor_api(self, input_tensor: np.ndarray) -> list[np.ndarray]:
        input_name = self.io["inputs"][0]["name"]
        input_dtype = self.trt.nptype(self.engine.get_tensor_dtype(input_name))
        input_array = np.ascontiguousarray(input_tensor.astype(input_dtype, copy=False))

        with self.torch.cuda.stream(self.stream):
            input_gpu = self.torch.from_numpy(input_array).to(self.device, non_blocking=True)
            self.context.set_input_shape(input_name, tuple(input_gpu.shape))
            self.context.set_tensor_address(input_name, input_gpu.data_ptr())

            outputs = []
            for tensor in self.io["outputs"]:
                name = tensor["name"]
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = self.trt.nptype(self.engine.get_tensor_dtype(name))
                output_gpu = self.torch.empty(shape, dtype=torch_dtype(dtype), device=self.device)
                self.context.set_tensor_address(name, output_gpu.data_ptr())
                outputs.append(output_gpu)

            self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)

        self.stream.synchronize()
        return [output.detach().cpu().numpy().copy() for output in outputs]

    def postprocess(self, raw_output: np.ndarray, original_shape: tuple[int, int]) -> list[dict]:
        meta = getattr(self, "meta", meta_from_shape(original_shape, self.input_size))
        return parse_yolo_output(
            raw_output,
            meta,
            conf_thresh=self.conf_thresh,
            iou_thresh=self.iou_thresh,
            class_names=self.class_names,
        )

    def inspect_io(self) -> dict:
        if self.has_tensor_api():
            inputs = []
            outputs = []
            for idx in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(idx)
                is_input = self.engine.get_tensor_mode(name) == self.trt.TensorIOMode.INPUT
                item = {"name": name, "index": idx, "is_input": is_input}
                if is_input:
                    inputs.append(item)
                else:
                    outputs.append(item)
            return {"inputs": inputs, "outputs": outputs}

        inputs = []
        outputs = []
        for idx in range(self.engine.num_bindings):
            is_input = self.engine.binding_is_input(idx)
            item = {"name": self.engine.get_binding_name(idx), "index": idx, "is_input": is_input}
            if is_input:
                inputs.append(item)
            else:
                outputs.append(item)
        return {"inputs": inputs, "outputs": outputs}

    def has_tensor_api(self) -> bool:
        return hasattr(self.engine, "num_io_tensors")


def torch_dtype(dtype: np.dtype):
    import torch

    dtype = np.dtype(dtype)
    if dtype == np.float32:
        return torch.float32
    if dtype == np.float16:
        return torch.float16
    if dtype == np.int32:
        return torch.int32
    if dtype == np.int64:
        return torch.int64
    if dtype == np.int8:
        return torch.int8
    if dtype == np.bool_:
        return torch.bool
    raise TypeError(f"unsupported TensorRT output dtype: {dtype}")


def benchmark(detector: TRTDetector, image: np.ndarray, n_runs: int = 100, warmup: int = 10) -> dict:
    for _ in range(warmup):
        detector.predict(image)

    start = time.perf_counter()
    for _ in range(n_runs):
        detector.predict(image)
    elapsed = time.perf_counter() - start
    avg_ms = elapsed * 1000.0 / n_runs
    return {"avg_ms": avg_ms, "fps": 1000.0 / avg_ms}


def draw_detections(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    canvas = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = np.asarray(detection["bbox"]).astype(int).tolist()
        label = detection.get("class_name", str(detection["class_id"]))
        text = f"{label} {detection['confidence']:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 220, 120), 2)
        cv2.putText(canvas, text, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 120), 1)
    return canvas


def meta_from_shape(original_shape: tuple[int, int], input_size: int) -> LetterboxMeta:
    height, width = original_shape
    scale = min(input_size / height, input_size / width)
    pad_x = (input_size - round(width * scale)) / 2.0
    pad_y = (input_size - round(height * scale)) / 2.0
    return LetterboxMeta(scale, pad_x, pad_y, (height, width), (input_size, input_size))


def load_class_names(path: str | None) -> dict[int, str] | None:
    if path is None:
        return None
    with open(resolve_path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    names = data.get("names", data)
    return {int(key): str(value) for key, value in names.items()}


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return ROOT / resolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TensorRT YOLO inference")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--names", default="configs/ycb_dataset.yaml")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--benchmark", type=int, default=0)
    args = parser.parse_args()

    image = cv2.imread(str(resolve_path(args.image)), cv2.IMREAD_COLOR)
    detector = TRTDetector(
        args.engine,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        input_size=args.imgsz,
        class_names=load_class_names(args.names),
    )
    detections = detector.predict(image)
    print(json.dumps(detections, indent=2))

    if args.output:
        cv2.imwrite(str(resolve_path(args.output)), draw_detections(image, detections))
    if args.benchmark > 0:
        print(json.dumps(benchmark(detector, image, n_runs=args.benchmark), indent=2))
