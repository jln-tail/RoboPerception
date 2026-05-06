from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LetterboxMeta:
    scale: float
    pad_x: float
    pad_y: float
    original_shape: tuple[int, int]
    input_shape: tuple[int, int]


def preprocess_image(image: np.ndarray, input_size: int = 640) -> tuple[np.ndarray, LetterboxMeta]:
    padded, meta = letterbox(image, input_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), meta


def letterbox(image: np.ndarray, input_size: int = 640, color: tuple[int, int, int] = (114, 114, 114)):
    height, width = image.shape[:2]
    scale = min(input_size / height, input_size / width)
    resized_w = int(round(width * scale))
    resized_h = int(round(height * scale))

    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_w = input_size - resized_w
    pad_h = input_size - resized_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    meta = LetterboxMeta(
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        original_shape=(height, width),
        input_shape=(input_size, input_size),
    )
    return padded, meta


def parse_yolo_output(
    output: np.ndarray,
    meta: LetterboxMeta,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    class_names: dict[int, str] | None = None,
) -> list[dict]:
    pred = normalize_output(output)
    if pred.shape[1] == 6:
        boxes = pred[:, :4]
        scores = pred[:, 4]
        class_ids = pred[:, 5].astype(np.int32)
    else:
        boxes = xywh_to_xyxy(pred[:, :4])
        class_scores = pred[:, 4:]
        class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
        scores = class_scores[np.arange(len(class_scores)), class_ids]

    keep = scores >= conf_thresh
    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]
    if len(boxes) == 0:
        return []

    boxes = scale_boxes(boxes, meta)
    keep_indices = class_aware_nms(boxes, scores, class_ids, iou_thresh)
    detections = []
    for idx in keep_indices:
        class_id = int(class_ids[idx])
        detection = {
            "bbox": boxes[idx].tolist(),
            "confidence": float(scores[idx]),
            "class_id": class_id,
        }
        if class_names is not None:
            detection["class_name"] = class_names.get(class_id, str(class_id))
        detections.append(detection)
    return detections


def normalize_output(output: np.ndarray) -> np.ndarray:
    pred = np.asarray(output)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        pred = pred.reshape(pred.shape[0], -1)
    if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 256:
        pred = pred.T
    return pred.astype(np.float32, copy=False)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    converted = boxes.copy()
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return converted


def scale_boxes(boxes: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    scaled = boxes.copy()
    scaled[:, [0, 2]] = (scaled[:, [0, 2]] - meta.pad_x) / meta.scale
    scaled[:, [1, 3]] = (scaled[:, [1, 3]] - meta.pad_y) / meta.scale

    height, width = meta.original_shape
    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]], 0, width - 1)
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]], 0, height - 1)
    return scaled


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float,
) -> list[int]:
    kept = []
    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        kept.extend(indices[nms(boxes[indices], scores[indices], iou_thresh)].tolist())
    return sorted(kept, key=lambda idx: float(scores[idx]), reverse=True)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0:
        current = order[0]
        keep.append(int(current))
        if len(order) == 1:
            break
        ious = box_iou(boxes[current], boxes[order[1:]])
        order = order[1:][ious <= iou_thresh]
    return keep


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)
