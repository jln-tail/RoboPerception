import argparse
import csv
import json
from pathlib import Path


def load_tracks(json_dir: str) -> dict:
    tracks = {}
    for frame_idx, path in enumerate(sorted(Path(json_dir).glob("*.json"))):
        with open(path, encoding="utf-8") as f:
            records = json.load(f)

        for record_idx, record in enumerate(records):
            track_id = record.get("track_id")
            key = track_id if track_id is not None else f"{record['class_name']}:{record_idx}"
            track = tracks.setdefault(
                key,
                {
                    "track": key,
                    "class_name": record["class_name"],
                    "frames": set(),
                    "bbox_z": [],
                    "visible_z": [],
                    "bbox_missing": 0,
                    "visible_missing": 0,
                },
            )
            track["frames"].add(frame_idx)
            add_z(track, "bbox", record.get("bbox_center_3d") or record.get("position_3d"))
            add_z(track, "visible", record.get("visible_center_3d"))
    return tracks


def add_z(track: dict, name: str, center):
    if center is None:
        track[f"{name}_missing"] += 1
        return
    track[f"{name}_z"].append(float(center[2]))


def summarize(tracks: dict, min_frames: int) -> list[dict]:
    rows = []
    for track in tracks.values():
        frame_count = len(track["frames"])
        if frame_count < min_frames:
            continue

        bbox = stats(track["bbox_z"])
        visible = stats(track["visible_z"])
        rows.append(
            {
                "track": track["track"],
                "class_name": track["class_name"],
                "frames": frame_count,
                "bbox_n": bbox["n"],
                "bbox_missing": track["bbox_missing"],
                "bbox_mean_z": bbox["mean"],
                "bbox_std_z": bbox["std"],
                "visible_n": visible["n"],
                "visible_missing": track["visible_missing"],
                "visible_mean_z": visible["mean"],
                "visible_std_z": visible["std"],
                "std_delta": none_if_missing(bbox["std"], visible["std"]),
            }
        )
    return sorted(rows, key=lambda row: (row["class_name"], str(row["track"])))


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "std": None}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {"n": len(values), "mean": mean, "std": variance**0.5}


def none_if_missing(bbox_std, visible_std):
    if bbox_std is None or visible_std is None:
        return None
    return visible_std - bbox_std


def print_rows(rows: list[dict]):
    headers = [
        "track",
        "class",
        "frames",
        "bbox_n",
        "bbox_miss",
        "bbox_std_z",
        "visible_n",
        "visible_miss",
        "visible_std_z",
        "delta",
    ]
    print(" ".join(f"{header:>14}" for header in headers))
    for row in rows:
        values = [
            row["track"],
            row["class_name"],
            row["frames"],
            row["bbox_n"],
            row["bbox_missing"],
            format_float(row["bbox_std_z"]),
            row["visible_n"],
            row["visible_missing"],
            format_float(row["visible_std_z"]),
            format_float(row["std_delta"]),
        ]
        print(" ".join(f"{str(value):>14}" for value in values))


def format_float(value):
    if value is None:
        return "NA"
    return f"{value:.5f}"


def write_csv(rows: list[dict], path: str):
    if not path:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare bbox-center and visible-mask depth stability")
    parser.add_argument("--json-dir", required=True)
    parser.add_argument("--min-frames", type=int, default=3)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()

    rows = summarize(load_tracks(args.json_dir), args.min_frames)
    print_rows(rows)
    write_csv(rows, args.csv)
