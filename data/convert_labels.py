"""YCB-Video 标注转换脚本: BOP YCB-V 场景式目录 → YOLO 检测格式。

本仓库 `data/download.py` 拉下来的是 **BOP 版 YCB-V**（bop-benchmark/ycbv，
HuggingFace 镜像）。它是 **BOP "scenewise" 布局**，**不是**原始 PoseCNN
那种 ``*-color.png`` / ``*-label.png`` 扁平命名。转换脚本按 BOP 格式来写。

典型磁盘结构（以你本机为例）::

    data/ycb-video/
      ycbv_train_pbr/
        train_pbr/
          000000/
            rgb/          000000.jpg 000001.jpg ...        # 注意 train_pbr 多为 .jpg
            depth/        000000.png ...                   # 16-bit
            mask/         000000_000000.png  000000_000001.png ...
            mask_visib/   000000_000000.png  ...           # "可见" mask
            scene_camera.json         # 每帧 cam_K, depth_scale
            scene_gt.json             # 每帧 instances: obj_id (1..21), R, t
            scene_gt_info.json        # 每帧 instances: bbox_visib/bbox_obj/visib_fract
          000001/ ...
      ycbv_test_all/
        test/
          000048/  rgb/*.png          # 注意 test 多为 .png
                   mask/ mask_visib/
                   scene_*.json
          000049/ ...

输出（YOLO 检测格式，供 Ultralytics 读）::

    <output>/images/train/<SCENE>_<IMID>.<ext>
    <output>/images/val/...
    <output>/images/test/...
    <output>/labels/train/<SCENE>_<IMID>.txt       # 每行: class_id cx cy w h (归一化)
    <output>/labels/val/...
    <output>/labels/test/...

和 `configs/ycb_dataset.yaml` 对齐:
    path: data/ycb-video        # 本脚本的 --output
    train: images/train
    val:   images/val
    test:  images/test
    names: 21 类 (obj_id 1..21 → YOLO class_id 0..20)

用法::

    python data/convert_labels.py --ycb-root data/ycb-video/ --output data/ycb-video/
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


YCB_CLASSES = [
    "master_chef_can", "cracker_box", "sugar_box", "tomato_soup_can",
    "mustard_bottle", "tuna_fish_can", "pudding_box", "gelatin_box",
    "potted_meat_can", "banana", "pitcher_base", "bleach_cleanser",
    "bowl", "mug", "power_drill", "wood_block", "scissors",
    "large_marker", "large_clamp", "extra_large_clamp", "foam_brick",
]

# 常见 RGB 扩展名（train_pbr 通常 .jpg，test 通常 .png）
RGB_EXTS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# 基础工具（已实现，供你的 convert_sequence 调用）
# ---------------------------------------------------------------------------

def mask_to_bbox(mask: np.ndarray | None) -> tuple[int, int, int, int] | None:
    """从二值 mask 提取 bounding box。

    Args:
        mask: 二值图像 (H, W)，非零即前景

    Returns:
        (x1, y1, x2, y2) 或 None (mask 为空时)。
        x2/y2 使用 Python 切片式的 exclusive 坐标，便于计算宽高。
    """
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bbox_to_yolo(bbox: tuple[int, int, int, int], img_w: int, img_h: int) -> str:
    """将像素 bbox (x1,y1,x2,y2 exclusive) 转为 YOLO 归一化格式 "cx cy w h"。"""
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
    """读取 BOP 的 scene_*.json（key 通常是字符串形式的 image id）。"""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_rgb_file(rgb_dir: Path, imid: int) -> Path | None:
    """BOP 里 RGB 扩展名不固定：按 6 位补零 + 候选扩展名查找。"""
    stem = f"{imid:06d}"
    for ext in RGB_EXTS:
        p = rgb_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def scene_output_prefix(scene_dir: Path) -> str:
    """生成稳定且不易冲突的场景前缀。

    BOP 不同分包可能复用同一个场景号（例如 train_pbr/000048 和 test/000048），
    所以输出名不能只用 scene_dir.name。
    """
    parent = scene_dir.parent.name
    grandparent = scene_dir.parent.parent.name
    parts = [scene_dir.name]
    if parent:
        parts.insert(0, parent)
    if grandparent.startswith("ycbv_"):
        parts.insert(0, grandparent)
    return "_".join(parts)


def scene_key_from_stem(stem: str) -> str:
    """从 <SCENE_KEY>_<IMID> 文件 stem 中还原场景 key。"""
    scene_key, sep, imid = stem.rpartition("_")
    if sep and imid.isdigit():
        return scene_key
    return stem


def is_benchmark_scene(scene_key: str) -> bool:
    """判断场景是否应保留为 benchmark/test split。"""
    return scene_key.startswith((
        "ycbv_test_all_test_",
        "ycbv_test_bop19_test_",
        "test_",
    ))


def copy_yolo_pair(
    img_path: Path,
    flat_labels_dir: Path,
    out_root: Path,
    split: str,
) -> None:
    """复制一张图和对应 YOLO label 到目标 split。"""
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
    """清理脚本生成的 YOLO split 目录，避免重复转换时残留旧文件。"""
    for kind in ("images", "labels"):
        for split in splits:
            path = out_root / kind / split
            if path.exists():
                shutil.rmtree(path)


# ---------------------------------------------------------------------------
# 需要你实现
# ---------------------------------------------------------------------------

def convert_sequence(
    scene_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    *,
    use_mask_visib: bool = True,
    min_visib_fract: float = 0.1,
) -> int:
    """把 **一个 BOP 场景目录** 转成 YOLO 检测标签。

    ``scene_dir`` 示例：
        data/ycb-video/ycbv_train_pbr/train_pbr/000042
        data/ycb-video/ycbv_test_all/test/000048

    Args:
        scene_dir: 单个 BOP 场景目录，里面应有 rgb/、scene_gt.json、
            scene_gt_info.json、以及 mask/ 或 mask_visib/（可选）
        out_images_dir: 输出图像目录（扁平：<SCENE>_<IMID>.<ext>）
        out_labels_dir: 输出标签目录（扁平：<SCENE>_<IMID>.txt）
        use_mask_visib: True 用 mask_visib/，False 用 mask/
        min_visib_fract: 过滤 scene_gt_info 中 visib_fract 太小的实例
            （遮挡过重的框对 2D 检测训练是噪声；经验值 0.1 起步）

    Returns:
        成功写出的标签文件数量。

    注意事项:
        * ``depth`` 在 BOP 是 16-bit PNG，本函数**不处理深度**（只做 2D 检测标签）。
          深度后续在 localization/ 里用。
        * mask PNG 通常是 0/255；``mask_to_bbox`` 里用 ``mask > 0`` 判定，兼容。
        * train_pbr 的 RGB 常是 ``.jpg``，test 常是 ``.png``；用 ``find_rgb_file`` 兼容。
    """
    n_written = 0
    scene_id = scene_output_prefix(scene_dir)
    rgb_dir = scene_dir / "rgb"
    if use_mask_visib:
        mask_dir = scene_dir / "mask_visib"
    else:
        mask_dir = scene_dir / "mask"
    if not mask_dir.is_dir() and use_mask_visib:
        fallback = scene_dir / "mask"
        if fallback.is_dir():
            print(f"[WARN] {mask_dir} 不存在，改用 {fallback}")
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
            yolo = bbox_to_yolo(bbox, w, h)
            lines.append(f"{class_id} {yolo}")
        stem = f"{scene_id}_{int(imid_str):06d}"
        text = "\n".join(lines)
        p = out_labels_dir / f"{stem}.txt"
        p.write_text(text, encoding="utf-8")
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
    """把扁平输出按 **场景 ID** 分成 train/val，移动到最终 YOLO 目录。

    输入（convert_sequence 的产物）::

        flat_images_dir/   <SCENE>_<IMID>.<ext>
        flat_labels_dir/   <SCENE>_<IMID>.txt

    输出（与 configs/ycb_dataset.yaml 对齐）::

        out_root/images/train/<SCENE>_<IMID>.<ext>
        out_root/images/val/...
        out_root/labels/train/<SCENE>_<IMID>.txt
        out_root/labels/val/...

    Args:
        flat_images_dir: 扁平图像目录
        flat_labels_dir: 扁平标签目录
        out_root: 最终输出根（--output，比如 data/ycb-video/）
        train_ratio: 训练集比例（按 **场景** 划分，不按帧）
        seed: 随机种子，便于复现

    Returns:
        ``{"train": N_train_imgs, "val": N_val_imgs}``

    建议实现::

        1. 收集所有不同的 SCENE（从文件名前缀切出来）
        2. random.Random(seed).shuffle(scenes)
        3. 按 train_ratio 切两组
        4. 遍历扁平目录，每个文件按 SCENE 属于哪一组，move/copy 到
           out_root/{images,labels}/{train,val}/ 对应子目录
        5. 返回统计

    注意：**不要按帧随机切**。同序列的相邻帧高度相关，按帧切会让 val 泄漏。
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    if not flat_images_dir.is_dir():
        raise FileNotFoundError(f"flat_images_dir not found: {flat_images_dir}")
    if not flat_labels_dir.is_dir():
        raise FileNotFoundError(f"flat_labels_dir not found: {flat_labels_dir}")

    image_paths = sorted(
        p for p in flat_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in RGB_EXTS
    )
    if not image_paths:
        return {"train": 0, "val": 0}

    scenes = sorted({scene_key_from_stem(p.stem) for p in image_paths})
    rng = random.Random(seed)
    rng.shuffle(scenes)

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
    """按数据来源划分 YOLO 数据集。

    * ``ycbv_train_pbr`` 场景按场景切成 train/val。
    * ``ycbv_test_all`` / ``ycbv_test_bop19`` 场景完整保留为 test。

    这样训练集不会偷看官方测试场景，后续 benchmark 更干净。
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    if not flat_images_dir.is_dir():
        raise FileNotFoundError(f"flat_images_dir not found: {flat_images_dir}")
    if not flat_labels_dir.is_dir():
        raise FileNotFoundError(f"flat_labels_dir not found: {flat_labels_dir}")

    image_paths = sorted(
        p for p in flat_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in RGB_EXTS
    )
    if not image_paths:
        return {"train": 0, "val": 0, "test": 0}

    trainval_scenes = sorted({
        scene_key_from_stem(p.stem)
        for p in image_paths
        if not is_benchmark_scene(scene_key_from_stem(p.stem))
    })
    rng = random.Random(seed)
    rng.shuffle(trainval_scenes)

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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def discover_scene_dirs(ycb_root: Path) -> list[Path]:
    """在 --ycb-root 下自动发现 BOP 场景目录。

    会匹配:
        <ycb_root>/ycbv_train_pbr/train_pbr/*/
        <ycb_root>/ycbv_test_all/test/*/
        <ycb_root>/ycbv_test_bop19/test/*/
        <ycb_root>/train_pbr/*/        (兼容你把 split 直接放根目录的情况)
        <ycb_root>/test/*/

    返回所有 **同时含有 scene_gt.json** 的子目录。
    """
    candidates: list[Path] = []
    patterns = [
        "ycbv_train_pbr/train_pbr/*",
        "ycbv_test_all/test/*",
        "ycbv_test_bop19/test/*",
        "train_pbr/*",
        "test/*",
    ]
    for pat in patterns:
        for p in ycb_root.glob(pat):
            if p.is_dir() and (p / "scene_gt.json").is_file():
                candidates.append(p)
    return sorted(set(candidates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert BOP YCB-V to YOLO format")
    parser.add_argument("--ycb-root", type=str, required=True,
                        help="BOP YCB-V 根目录 (例如 data/ycb-video/)")
    parser.add_argument("--output", type=str, required=True,
                        help="YOLO 数据根 (会创建 images/{train,val}, labels/{train,val})")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--split-strategy", choices=["source", "mixed"],
                        default="source",
                        help="source: train_pbr -> train/val, test_all -> test; mixed: all scenes -> train/val")
    parser.add_argument("--mask-source", choices=["mask_visib", "mask"],
                        default="mask_visib",
                        help="用哪一套 mask 生成 bbox")
    parser.add_argument("--min-visib", type=float, default=0.1,
                        help="过滤 scene_gt_info.visib_fract 小于该值的实例")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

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

    print("\n[INFO] Convert done.")
    print(f"       scenes: {len(scenes)}")
    print(f"       frames: {total_frames}")
    print(f"       train:  {counts['train']}")
    print(f"       val:    {counts['val']}")
    if "test" in counts:
        print(f"       test:   {counts['test']}")
    print(f"       classes: {len(YCB_CLASSES)}")
