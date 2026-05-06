from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    bbox: np.ndarray
    confidence: float
    class_id: int
    class_name: str


class YOLODetector:
    def __init__(self, weights_path: str, device: str | int | None = None):
        from ultralytics import YOLO

        self.weights_path = weights_path
        self.device = device
        self.model = YOLO(weights_path)

    def predict(self, image: np.ndarray, conf: float = 0.25) -> list[Detection]:
        kwargs = {"conf": conf, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.predict(image, **kwargs)
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections = []
        for box in boxes:
            class_id = int(box.cls.item())
            detections.append(
                Detection(
                    bbox=box.xyxy[0].cpu().numpy(),
                    confidence=float(box.conf.item()),
                    class_id=class_id,
                    class_name=self.class_name(class_id),
                )
            )
        return detections

    def class_name(self, class_id: int) -> str:
        names = self.model.names
        if isinstance(names, dict):
            return names.get(class_id, str(class_id))
        if 0 <= class_id < len(names):
            return names[class_id]
        return str(class_id)


class TensorRTYOLODetector:
    def __init__(
        self,
        engine_path: str,
        class_names: dict[int, str] | None = None,
        input_size: int = 640,
        iou_thresh: float = 0.45,
    ):
        from deploy.trt_inference import TRTDetector

        self.model = TRTDetector(
            engine_path,
            conf_thresh=0.25,
            iou_thresh=iou_thresh,
            input_size=input_size,
            class_names=class_names,
        )

    def predict(self, image: np.ndarray, conf: float = 0.25) -> list[Detection]:
        self.model.conf_thresh = conf
        return [
            Detection(
                bbox=np.asarray(item["bbox"], dtype=np.float32),
                confidence=float(item["confidence"]),
                class_id=int(item["class_id"]),
                class_name=str(item.get("class_name", item["class_id"])),
            )
            for item in self.model.predict(image)
        ]
