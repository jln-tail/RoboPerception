import cv2
import numpy as np


def draw_results(image: np.ndarray, results: list[dict], alpha: float = 0.75) -> np.ndarray:
    canvas = image.copy()
    overlay = canvas.copy()
    has_mask = False

    for idx, result in enumerate(results):
        track_id = result.get("track_id")
        color = color_for_id(track_id if track_id is not None else idx)

        mask = result.get("mask")
        if mask is not None:
            overlay[mask.astype(bool)] = color
            has_mask = True

    if has_mask:
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0)

    for idx, result in enumerate(results):
        track_id = result.get("track_id")
        color = color_for_id(track_id if track_id is not None else idx)
        bbox = np.asarray(result["bbox"]).reshape(-1)[:4].astype(int)
        x1, y1, x2, y2 = bbox.tolist()

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            format_label(result),
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

        position = result.get("position_3d")
        if position is not None:
            position = np.asarray(position).reshape(-1)[:3]
        if position is not None and len(position) == 3 and np.isfinite(position).all():
            cx = int(round((x1 + x2) * 0.5))
            cy = int(round((y1 + y2) * 0.5))
            cv2.putText(
                canvas,
                f"({position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f})m",
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    return canvas


def format_label(result: dict) -> str:
    prefix = ""
    if result.get("track_id") is not None:
        prefix = f"#{result['track_id']} "
    return f"{prefix}{result['class_name']} {result['confidence']:.2f}"


def color_for_id(value) -> tuple[int, int, int]:
    seed = int(value) if value is not None else 0
    return (
        64 + 37 * seed % 191,
        64 + 17 * seed % 191,
        64 + 97 * seed % 191,
    )
