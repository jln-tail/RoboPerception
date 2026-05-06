from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


YCB_CLASSES = [
    "master_chef_can",
    "cracker_box",
    "sugar_box",
    "tomato_soup_can",
    "mustard_bottle",
    "tuna_fish_can",
    "pudding_box",
    "gelatin_box",
    "potted_meat_can",
    "banana",
    "pitcher_base",
    "bleach_cleanser",
    "bowl",
    "mug",
    "power_drill",
    "wood_block",
    "scissors",
    "large_marker",
    "large_clamp",
    "extra_large_clamp",
    "foam_brick",
]

RGB_EXTS = (".jpg", ".jpeg", ".png")


def mask_to_bbox(mask: np.ndarray | None) -> tuple[int, int, int, int] | None:
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bbox_to_yolo(bbox: tuple[int, int, int, int], img_w: int, img_h: int) -> str:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, img_w))
    x2 = max(0, min(x2, img_w))
    y1 = max(0, min(y1, img_h))
    y2 = max(0, min(y2, img_h))
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return f"{cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_rgb_file(rgb_dir: Path, imid: int) -> Path | None:
    stem = f"{imid:06d}"
    for ext in RGB_EXTS:
        path = rgb_dir / f"{stem}{ext}"
        if path.is_file():
            return path
    return None


def scene_output_prefix(scene_dir: Path) -> str:
    parent = scene_dir.parent.name
    grandparent = scene_dir.parent.parent.name
    parts = [scene_dir.name]
    if parent:
        parts.insert(0, parent)
    if grandparent.startswith("ycbv_"):
        parts.insert(0, grandparent)
    return "_".join(parts)


def scene_key_from_stem(stem: str) -> str:
    scene_key, sep, imid = stem.rpartition("_")
    if sep and imid.isdigit():
        return scene_key
    return stem


def is_benchmark_scene(scene_key: str) -> bool:
    return scene_key.startswith(
        (
            "ycbv_test_all_test_",
            "ycbv_test_bop19_test_",
            "test_",
        )
    )


def copy_yolo_pair(img_path: Path, flat_labels_dir: Path, out_root: Path, split: str) -> None:
    label_path = flat_labels_dir / f"{img_path.stem}.txt"
    out_img = out_root / "images" / split / img_path.name
    out_label = out_root / "labels" / split / f"{img_path.stem}.txt"

    shutil.copy2(img_path, out_img)
    if label_path.is_file():
        shutil.copy2(label_path, out_label)
    else:
        out_label.write_text("", encoding="utf-8")
        print(f"[WARN] Label not found, wrote empty label: {label_path}")


def clean_yolo_splits(out_root: Path, splits: tuple[str, ...]) -> None:
    for kind in ("images", "labels"):
        for split in splits:
            path = out_root / kind / split
            if path.exists():
                shutil.rmtree(path)


def convert_sequence(
    scene_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    *,
    use_mask_visib: bool = True,
    min_visib_fract: float = 0.1,
) -> int:
    n_written = 0
    scene_id = scene_output_prefix(scene_dir)
    rgb_dir = scene_dir / "rgb"
    mask_dir = scene_dir / ("mask_visib" if use_mask_visib else "mask")
    if not mask_dir.is_dir() and use_mask_visib:
        fallback = scene_dir / "mask"
        if fallback.is_dir():
            print(f"[WARN] {mask_dir} not found, using {fallback}")
            mask_dir = fallback

    scene_gt_info = load_json(scene_dir / "scene_gt_info.json")
    scene_gt = load_json(scene_dir / "scene_gt.json")
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    out_images_dir.mkdir(parents=True, exist_ok=True)

    for imid_str, instances in sorted(scene_gt.items(), key=lambda item: int(item[0])):
        lines = []
        rgb_path = find_rgb_file(rgb_dir, int(imid_str))
        if rgb_path is None:
            print(f"[WARN] RGB not found: {scene_dir}/rgb/{int(imid_str):06d}.*")
            continue

        img = cv2.imread(str(rgb_path))
        if img is None:
            print(f"[WARN] RGB read failed: {rgb_path}")
            continue

        h, w = img.shape[:2]
        infos = scene_gt_info.get(imid_str, [])
        for inst_idx, inst in enumerate(instances):
            info = infos[inst_idx] if inst_idx < len(infos) else {}
            if info.get("visib_fract", 1.0) < min_visib_fract:
                continue

            class_id = inst["obj_id"] - 1
            if not 0 <= class_id < len(YCB_CLASSES):
                print(f"[WARN] Skip invalid obj_id={inst['obj_id']} in {scene_dir} frame {imid_str}")
                continue

            mask_path = mask_dir / f"{int(imid_str):06d}_{inst_idx:06d}.png"
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            bbox = mask_to_bbox(mask)
            if bbox is None:
                continue

            lines.append(f"{class_id} {bbox_to_yolo(bbox, w, h)}")

        stem = f"{scene_id}_{int(imid_str):06d}"
        (out_labels_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        shutil.copy2(rgb_path, out_images_dir / f"{stem}{rgb_path.suffix}")
        n_written += 1
    return n_written


def split_dataset(
    flat_images_dir: Path,
    flat_labels_dir: Path,
    out_root: Path,
    train_ratio: float = 0.8,
    seed: int = 0,
) -> dict[str, int]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    if not flat_images_dir.is_dir():
        raise FileNotFoundError(f"flat_images_dir not found: {flat_images_dir}")
    if not flat_labels_dir.is_dir():
        raise FileNotFoundError(f"flat_labels_dir not found: {flat_labels_dir}")

    image_paths = sorted(p for p in flat_images_dir.iterdir() if p.is_file() and p.suffix.lower() in RGB_EXTS)
    if not image_paths:
        return {"train": 0, "val": 0}

    scenes = sorted({scene_key_from_stem(p.stem) for p in image_paths})
    random.Random(seed).shuffle(scenes)

    n_train_scenes = int(len(scenes) * train_ratio)
    if len(scenes) > 1:
        n_train_scenes = min(max(1, n_train_scenes), len(scenes) - 1)
    train_scenes = set(scenes[:n_train_scenes])

    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    for img_path in image_paths:
        scene_key = scene_key_from_stem(img_path.stem)
        split = "train" if scene_key in train_scenes else "val"
        copy_yolo_pair(img_path, flat_labels_dir, out_root, split)
        counts[split] += 1
    return counts


def split_dataset_by_source(
    flat_images_dir: Path,
    flat_labels_dir: Path,
    out_root: Path,
    train_ratio: float = 0.8,
    seed: int = 0,
) -> dict[str, int]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    if not flat_images_dir.is_dir():
        raise FileNotFoundError(f"flat_images_dir not found: {flat_images_dir}")
    if not flat_labels_dir.is_dir():
        raise FileNotFoundError(f"flat_labels_dir not found: {flat_labels_dir}")

    image_paths = sorted(p for p in flat_images_dir.iterdir() if p.is_file() and p.suffix.lower() in RGB_EXTS)
    if not image_paths:
        return {"train": 0, "val": 0, "test": 0}

    trainval_scenes = sorted(
        {
            scene_key_from_stem(p.stem)
            for p in image_paths
            if not is_benchmark_scene(scene_key_from_stem(p.stem))
        }
    )
    random.Random(seed).shuffle(trainval_scenes)

    n_train_scenes = int(len(trainval_scenes) * train_ratio)
    if len(trainval_scenes) > 1:
        n_train_scenes = min(max(1, n_train_scenes), len(trainval_scenes) - 1)
    train_scenes = set(trainval_scenes[:n_train_scenes])

    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    for img_path in image_paths:
        scene_key = scene_key_from_stem(img_path.stem)
        if is_benchmark_scene(scene_key):
            split = "test"
        else:
            split = "train" if scene_key in train_scenes else "val"
        copy_yolo_pair(img_path, flat_labels_dir, out_root, split)
        counts[split] += 1
    return counts


def discover_scene_dirs(ycb_root: Path) -> list[Path]:
    candidates = []
    patterns = [
        "ycbv_train_pbr/train_pbr/*",
        "ycbv_test_all/test/*",
        "ycbv_test_bop19/test/*",
        "train_pbr/*",
        "test/*",
    ]
    for pattern in patterns:
        for path in ycb_root.glob(pattern):
            if path.is_dir() and (path / "scene_gt.json").is_file():
                candidates.append(path)
    return sorted(set(candidates))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert BOP YCB-V scenes to YOLO detection format")
    parser.add_argument("--ycb-root", type=str, required=True, help="BOP YCB-V root directory")
    parser.add_argument("--output", type=str, required=True, help="YOLO dataset root")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument(
        "--split-strategy",
        choices=["source", "mixed"],
        default="source",
        help="source keeps official test scenes in test; mixed splits all scenes into train/val",
    )
    parser.add_argument("--mask-source", choices=["mask_visib", "mask"], default="mask_visib")
    parser.add_argument("--min-visib", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ycb_root = Path(args.ycb_root).resolve()
    out_root = Path(args.output).resolve()

    scenes = discover_scene_dirs(ycb_root)
    if not scenes:
        raise SystemExit(f"[ERROR] No BOP scenes found under {ycb_root}")
    print(f"[INFO] Found {len(scenes)} BOP scenes")

    flat_root = out_root / "_flat"
    flat_images = flat_root / "images"
    flat_labels = flat_root / "labels"
    if flat_root.exists():
        print(f"[INFO] Removing stale temporary directory: {flat_root}")
        shutil.rmtree(flat_root)

    total_frames = 0
    for idx, scene in enumerate(scenes, start=1):
        n = convert_sequence(
            scene,
            flat_images,
            flat_labels,
            use_mask_visib=args.mask_source == "mask_visib",
            min_visib_fract=args.min_visib,
        )
        total_frames += n
        print(f"[INFO] [{idx}/{len(scenes)}] {scene} -> {n} frames")

    if args.split_strategy == "source":
        clean_yolo_splits(out_root, ("train", "val", "test"))
        counts = split_dataset_by_source(flat_images, flat_labels, out_root, args.train_ratio, args.seed)
    else:
        clean_yolo_splits(out_root, ("train", "val"))
        counts = split_dataset(flat_images, flat_labels, out_root, args.train_ratio, args.seed)

    shutil.rmtree(flat_root)
    print("[INFO] Convert done.")
    print(f"scenes: {len(scenes)}")
    print(f"frames: {total_frames}")
    print(f"train: {counts['train']}")
    print(f"val: {counts['val']}")
    if "test" in counts:
        print(f"test: {counts['test']}")
    print(f"classes: {len(YCB_CLASSES)}")


if __name__ == "__main__":
    main()
