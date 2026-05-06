from dataclasses import dataclass

import numpy as np


@dataclass
class TrackedObject:
    track_id: int
    bbox: np.ndarray
    confidence: float
    class_id: int
    class_name: str


class ObjectTracker:
    def __init__(
        self,
        model_path: str,
        tracker_config: str = "bytetrack.yaml",
        device: str | int | None = None,
    ):
        from ultralytics import YOLO

        self.tracker_config = tracker_config
        self.device = device
        self.model = YOLO(model_path)

    def update(self, frame: np.ndarray, conf: float = 0.25) -> list[TrackedObject]:
        kwargs = {
            "conf": conf,
            "persist": True,
            "tracker": self.tracker_config,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.track(frame, **kwargs)
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        tracked = []
        for box in boxes:
            if box.id is None:
                continue
            class_id = int(box.cls.item())
            tracked.append(
                TrackedObject(
                    track_id=int(box.id.item()),
                    bbox=box.xyxy[0].cpu().numpy(),
                    confidence=float(box.conf.item()),
                    class_id=class_id,
                    class_name=self.class_name(class_id),
                )
            )
        return tracked

    def class_name(self, class_id: int) -> str:
        names = self.model.names
        if isinstance(names, dict):
            return names.get(class_id, str(class_id))
        if 0 <= class_id < len(names):
            return names[class_id]
        return str(class_id)
