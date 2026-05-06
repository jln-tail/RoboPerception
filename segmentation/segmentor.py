from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentationResult:
    mask: np.ndarray
    bbox: np.ndarray
    score: float
    class_id: int
    class_name: str


class SAM2Segmentor:
    def __init__(
        self,
        checkpoint_path: str,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device: str | int = "cuda",
    ):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.model = build_sam2(model_cfg, checkpoint_path, device=device)
        self.predictor = SAM2ImagePredictor(self.model)

    def predict(self, image: np.ndarray, objects: list) -> list[SegmentationResult]:
        if not objects:
            return []

        image_rgb = image[:, :, ::-1].copy()
        self.predictor.set_image(image_rgb)

        segments = []
        for obj in objects:
            bbox = np.asarray(value_from(obj, "bbox")).reshape(-1)[:4]
            masks, scores, _ = self.predictor.predict(box=bbox, multimask_output=False)
            segments.append(
                SegmentationResult(
                    mask=np.asarray(masks[0]).astype(bool),
                    bbox=bbox,
                    score=float(np.asarray(scores).reshape(-1)[0]),
                    class_id=int(value_from(obj, "class_id")),
                    class_name=str(value_from(obj, "class_name")),
                )
            )
        return segments

    def predict_batch(self, image: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
        image_rgb = image[:, :, ::-1].copy()
        self.predictor.set_image(image_rgb)
        results = []
        for box in np.asarray(boxes).reshape(-1, 4):
            masks, _, _ = self.predictor.predict(box=box, multimask_output=False)
            results.append(np.asarray(masks[0]).astype(bool))
        return results


def value_from(obj, name: str):
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)
