"""BOP YCB-V 数据集下载脚本（可靠版）。

为什么要重写：
    100GB 级数据集用 urllib 裸下基本等于撞运气。本脚本以 ``huggingface_hub``
    为主后端，自带：断点续传、指数退避重试、并行 workers、本地缓存去重、
    大文件 ETag/LFS 校验。urllib 仅作 HF 不可用时的降级（含 Range 续传）。

重要提示（踩过坑）：
    ``ycbv_base.zip`` 只有 JSON/评测列表，**没有 RGB 图像**。
    想训练/推理必须下含图像的分包：``ycbv_test_all`` / ``ycbv_train_pbr``
    / ``ycbv_train_real`` 等。

常用命令：

    # 查看各分包说明与估算体积，以及每个 preset 的合计体积
    python data/download.py --sizes

    # YOLO 训练常用组合（~25 GB）：models + test_all + train_pbr
    python data/download.py --preset train-yolo

    # ~100 GB 全量常用：train-yolo + train_real 分卷（真实训练图）
    python data/download.py --preset full

    # 快速验证 pipeline（只要测试集，~3.5 GB）
    python data/download.py --preset demo

    # 只下单个分包
    python data/download.py --source bop-train-pbr

    # 已下好的 zip 原地校验 + 解压（不重下）
    python data/download.py --verify
    python data/download.py --zip-only data/ycb-video/ycbv_test_all.zip

分卷 zip（``ycbv_train_real.zip`` + ``.z01``）Python 原生不支持解压，
脚本会自动尝试 ``7z``（7-Zip，CLI 名 7z / 7z.exe）；没装则打印提示
让你手动右键解压。

官方说明: https://bop.felk.cvut.cz/datasets/
镜像: https://huggingface.co/datasets/bop-benchmark/ycbv
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HF_REPO_ID = "bop-benchmark/ycbv"
HF_REPO_TYPE = "dataset"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main"

BOP_YCBV_PARTS: dict[str, str] = {
    "bop-base": f"{HF_BASE_URL}/ycbv_base.zip",
    "bop-models": f"{HF_BASE_URL}/ycbv_models.zip",
    "bop-test-all": f"{HF_BASE_URL}/ycbv_test_all.zip",
    "bop-test-bop19": f"{HF_BASE_URL}/ycbv_test_bop19.zip",
    "bop-train-pbr": f"{HF_BASE_URL}/ycbv_train_pbr.zip",
    "bop-train-real-zip": f"{HF_BASE_URL}/ycbv_train_real.zip",
    "bop-train-real-z01": f"{HF_BASE_URL}/ycbv_train_real.z01",
}

BOP_YCBV_PARTS_DOC: dict[str, tuple[str, int]] = {
    # key -> (说明, 估算大小 MB)
    "bop-base": ("仅元数据/JSON/评测列表，没有 RGB 图像", 1),
    "bop-models": ("21 个物体的 3D 模型（PLY），不含训练图像", 500),
    "bop-test-all": ("官方测试集全部 RGB-D 场景（有图像）", 3500),
    "bop-test-bop19": ("BOP19 评测子集（有图像，比 test_all 小）", 1000),
    "bop-train-pbr": ("约 5 万张 PBR 合成训练图像（推荐训练）", 21000),
    "bop-train-real-zip": ("真实训练分卷 part1（与 .z01 合用 7-Zip 解压）", 40000),
    "bop-train-real-z01": ("真实训练分卷 part2", 35000),
}

PRESETS: dict[str, list[str]] = {
    "train-yolo": ["bop-models", "bop-test-all", "bop-train-pbr"],
    "full": [
        "bop-base",
        "bop-models",
        "bop-test-all",
        "bop-train-pbr",
        "bop-train-real-zip",
        "bop-train-real-z01",
    ],
    "demo": ["bop-test-all"],
    "demo-small": ["bop-test-bop19"],
    "metadata-only": ["bop-base"],
    "train-real": ["bop-train-real-zip", "bop-train-real-z01"],
}

PRESET_DOC: dict[str, str] = {
    "train-yolo": "YOLO 训练推荐：models + test_all + train_pbr",
    "full": "~100GB 全量：base + models + test_all + train_pbr + train_real 分卷",
    "demo": "只要测试集全部场景（最快跑通 pipeline）",
    "demo-small": "最小测试子集（BOP19）",
    "metadata-only": "只要元数据（JSON，没有图像）",
    "train-real": "只下真实训练分卷（需 7-Zip 解压）",
}


def _fmt_size(mb: float) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb:.0f} MB"


def _is_zip_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with path.open("rb") as f:
        return f.read(2) == b"PK"


def _disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    total, used, free = shutil.disk_usage(path)
    return free / (1024**3)


def _estimate_total_mb(parts: list[str]) -> int:
    return sum(BOP_YCBV_PARTS_DOC.get(p, ("", 0))[1] for p in parts)


def print_sizes() -> None:
    print("=== 各分包估算大小（粗略，以实际为准）===")
    for key, (doc, mb) in BOP_YCBV_PARTS_DOC.items():
        print(f"  {key:<24} {_fmt_size(mb):>10}  {doc}")
    print()
    print("=== Preset 合计估算 ===")
    for preset, parts in PRESETS.items():
        total = _estimate_total_mb(parts)
        print(f"  {preset:<16} {_fmt_size(total):>10}   ({PRESET_DOC.get(preset, '')})")


def print_list_parts() -> None:
    print("BOP YCB-V 各分包说明（只有含图像的包才能训练/推理）：\n")
    for k, (doc, mb) in BOP_YCBV_PARTS_DOC.items():
        url = BOP_YCBV_PARTS.get(k, "")
        print(f"  {k}  [{_fmt_size(mb)}]")
        print(f"      {doc}")
        if url:
            print(f"      {url}\n")


def _try_import_hf():
    try:
        from huggingface_hub import hf_hub_download  # noqa: F401

        return True
    except ImportError:
        return False


def _hf_filename_from_url(url: str) -> str:
    return url.rsplit("/", 1)[-1]


def download_with_hf(
    filename: str,
    output_dir: Path,
    workers: int = 4,
    max_retries: int = 5,
) -> Path:
    """用 huggingface_hub 下载单个文件到 output_dir / filename。

    自带续传/重试/ETag 校验；workers 控制单文件的并行分片数。
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    output_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            local_path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=filename,
                repo_type=HF_REPO_TYPE,
                local_dir=str(output_dir),
                force_download=False,
                max_workers=workers,
            )
            return Path(local_path)
        except (HfHubHTTPError, OSError, ConnectionError) as e:
            last_err = e
            wait = min(60, 2**attempt)
            print(f"[WARN] HF 下载失败 (try {attempt}/{max_retries}): {e}")
            print(f"       {wait}s 后重试...")
            time.sleep(wait)
    raise RuntimeError(f"HF 下载最终失败: {filename}: {last_err}")


def download_with_urllib_resume(
    url: str,
    dest: Path,
    chunk_size: int = 1024 * 1024,
    max_retries: int = 5,
) -> None:
    """urllib 单线程下载 + Range 断点续传 + 重试。降级用。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        existing = dest.stat().st_size if dest.exists() else 0
        headers = {
            "User-Agent": "Mozilla/5.0 RoboPerception-downloader",
        }
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                total_hdr = resp.headers.get("Content-Length")
                total_n = (existing + int(total_hdr)) if total_hdr else None
                mode = "ab" if resp.status == 206 else "wb"
                if mode == "wb":
                    existing = 0  # 服务器不支持 Range，只能从头来
                done = existing
                print(
                    f"[INFO] {'续传' if mode == 'ab' else '下载'} "
                    f"({existing / (1024**2):.1f} MB already) -> {dest}"
                )
                with dest.open(mode) as out:
                    last_print = 0
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if total_n and done - last_print > 50 * chunk_size:
                            pct = 100.0 * done / total_n
                            print(
                                f"       {done / (1024**2):.0f} "
                                f"/ {total_n / (1024**2):.0f} MB "
                                f"({pct:.1f}%)"
                            )
                            last_print = done
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = e
            wait = min(60, 2**attempt)
            print(f"[WARN] urllib 下载失败 (try {attempt}/{max_retries}): {e}; {wait}s 后重试")
            time.sleep(wait)
    raise RuntimeError(f"urllib 下载最终失败: {url}: {last_err}")


def extract_zip(zip_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting {zip_path.name} -> {output_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Zip 内部 CRC 校验失败: {bad}")
        zf.extractall(output_dir)
    print("[INFO] Extract done.")


def _has_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def extract_split_zip(primary_zip: Path, output_dir: Path) -> None:
    """分卷 zip (.zip + .z01) 解压：优先调用 7z。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    sibling_z01 = primary_zip.with_suffix(".z01")
    if not sibling_z01.exists():
        print(f"[WARN] 未找到同目录 {sibling_z01.name}，无法解压 {primary_zip.name}。")
        return

    if _has_cmd("7z"):
        exe = "7z"
    elif _has_cmd("7z.exe"):
        exe = "7z.exe"
    else:
        print(
            "[WARN] 未检测到 7-Zip CLI (7z)，无法解压分卷。\n"
            "       Windows: 装 7-Zip 后将安装目录加到 PATH，或右键 zip -> 7-Zip -> 解压到此处。\n"
            "       Linux:   apt install p7zip-full"
        )
        return

    print(f"[INFO] Using {exe} to extract split zip {primary_zip.name} -> {output_dir}")
    try:
        subprocess.run(
            [exe, "x", str(primary_zip), f"-o{output_dir}", "-y"],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"7z 解压失败: {e}") from e
    print("[INFO] Split zip extract done.")


def download_part(
    part_key: str,
    output_dir: Path,
    extract: bool,
    workers: int,
    force_urllib: bool,
) -> Path:
    if part_key not in BOP_YCBV_PARTS:
        keys = ", ".join(BOP_YCBV_PARTS)
        raise ValueError(f"Unknown part '{part_key}'. Choose: {keys}")

    url = BOP_YCBV_PARTS[part_key]
    filename = _hf_filename_from_url(url)
    target = output_dir / filename

    # Skip re-download if the file already exists and looks valid.
    if target.exists():
        size = target.stat().st_size
        if target.suffix.lower() == ".z01":
            print(f"[INFO] {filename} 已存在（{size / (1024**2):.1f} MB），跳过下载。")
        elif _is_zip_file(target):
            print(f"[INFO] {filename} 已存在且是有效 zip，跳过下载。")
        else:
            print(f"[WARN] {filename} 存在但不是有效 zip，将删除重下。")
            target.unlink()

    if not target.exists():
        backend = "urllib" if force_urllib or not _try_import_hf() else "hf"
        if backend == "hf":
            try:
                download_with_hf(filename, output_dir, workers=workers)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] HF 下载失败，降级 urllib: {e}")
                download_with_urllib_resume(url, target)
        else:
            if not force_urllib:
                print(
                    "[INFO] 未安装 huggingface_hub，使用 urllib（较慢，但支持 Range 续传）。\n"
                    "       建议: pip install -U huggingface_hub"
                )
            download_with_urllib_resume(url, target)

    # Sanity check
    if target.suffix.lower() == ".zip":
        if not _is_zip_file(target):
            raise RuntimeError(f"{target} 下载完不是有效 zip（可能是 HTML 错误页）。")

    if not extract:
        return target

    # Extract
    if target.suffix.lower() == ".z01":
        # 由 .zip 侧统一处理
        return target
    if target.stem == "ycbv_train_real":
        # 分卷：.zip + .z01
        sibling = output_dir / "ycbv_train_real.z01"
        if sibling.exists():
            extract_split_zip(target, output_dir / target.stem)
        else:
            print("[INFO] 跳过解压：还没 ycbv_train_real.z01。两卷都下完后再 --zip-only 解压。")
        return target

    extract_dir = output_dir / target.stem
    extract_zip(target, extract_dir)
    return target


def verify_all_zips(output_dir: Path) -> int:
    """对 output_dir 下已经存在的 ycbv_*.zip 做 CRC 校验。返回坏文件数。"""
    bad = 0
    for zp in sorted(output_dir.glob("ycbv_*.zip")):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                result = zf.testzip()
            if result is None:
                print(f"[OK]   {zp.name}")
            else:
                bad += 1
                print(f"[BAD]  {zp.name}  first bad entry: {result}")
        except zipfile.BadZipFile as e:
            bad += 1
            print(f"[BAD]  {zp.name}  {e}")
    if bad == 0:
        print("\n[INFO] 所有 zip 校验通过。")
    else:
        print(f"\n[WARN] {bad} 个 zip 损坏，建议删除后重新下载。")
    return bad


def download_preset(
    preset: str,
    output_dir: Path,
    extract: bool,
    workers: int,
    force_urllib: bool,
    skip_space_check: bool,
) -> None:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose: {', '.join(PRESETS)}")

    parts = PRESETS[preset]
    need_mb = _estimate_total_mb(parts)
    print(f"\n[INFO] Preset: {preset} -> {parts}")
    print(f"[INFO] 估算下载体积: {_fmt_size(need_mb)}\n")

    for p in parts:
        doc = BOP_YCBV_PARTS_DOC[p][0]
        print(f"       - {p}: {doc}")

    if not skip_space_check:
        free = _disk_free_gb(output_dir)
        need_gb = need_mb / 1024
        # 解压后会再占一次，所以按 2x 预留
        budget = need_gb * 2
        print(
            f"\n[INFO] {output_dir} 所在盘可用 {free:.1f} GB，"
            f"预估 {need_gb:.1f} GB + 解压共需 ~{budget:.1f} GB。"
        )
        if free < budget:
            resp = input("[WARN] 剩余空间可能不够，是否继续？(y/N) ").strip().lower()
            if resp != "y":
                print("[INFO] 已取消。")
                return

    if preset in {"train-real", "full"}:
        print(
            "\n[INFO] 真实训练集是分卷 zip。两卷都下完后脚本会尝试调用 7z 解压；\n"
            "       没装 7-Zip 就只能手动右键解压。"
        )

    for key in parts:
        download_part(
            key,
            output_dir,
            extract=extract,
            workers=workers,
            force_urllib=force_urllib,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BOP YCB-V 数据集下载（HuggingFace 优先，自动续传/重试/校验）。"
    )
    parser.add_argument("--output", type=str, default="data/ycb-video", help="Output directory")
    parser.add_argument(
        "--preset",
        type=str,
        default="train-yolo",
        choices=list(PRESETS.keys()),
        help="预设组合下载；--sizes 查看每个预设的估算体积",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        choices=list(BOP_YCBV_PARTS.keys()),
        help="只下某一个分包（覆盖 --preset）",
    )
    parser.add_argument("--no-extract", action="store_true", help="只下载，不解压")
    parser.add_argument("--workers", type=int, default=4, help="HF 并行分片数 (默认 4)")
    parser.add_argument("--force-urllib", action="store_true", help="调试：强制用 urllib 而不是 HF")
    parser.add_argument("--skip-space-check", action="store_true", help="跳过磁盘空间预检")
    parser.add_argument(
        "--zip-only",
        type=str,
        default=None,
        metavar="PATH",
        help="不下载，只解压指定 zip（分卷 zip 给 .zip 那个）",
    )
    parser.add_argument("--verify", action="store_true", help="校验 output 目录下所有 ycbv_*.zip")
    parser.add_argument("--list-parts", action="store_true", help="打印所有分包说明并退出")
    parser.add_argument("--sizes", action="store_true", help="打印各分包/preset 的体积估算并退出")
    args = parser.parse_args()

    if args.sizes:
        print_sizes()
        return
    if args.list_parts:
        print_list_parts()
        return

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if args.verify:
        rc = verify_all_zips(out)
        sys.exit(1 if rc else 0)

    if args.zip_only:
        zp = Path(args.zip_only)
        if not zp.is_file():
            sys.exit(f"[ERROR] File not found: {zp}")
        if zp.stem == "ycbv_train_real" and zp.suffix.lower() == ".zip":
            extract_split_zip(zp, out / zp.stem)
        else:
            if not _is_zip_file(zp):
                sys.exit(f"[ERROR] Not a valid zip: {zp}")
            extract_zip(zp, out / zp.stem)
        return

    extract = not args.no_extract

    try:
        if args.source is not None:
            download_part(
                args.source,
                out,
                extract=extract,
                workers=args.workers,
                force_urllib=args.force_urllib,
            )
        else:
            download_preset(
                args.preset,
                out,
                extract=extract,
                workers=args.workers,
                force_urllib=args.force_urllib,
                skip_space_check=args.skip_space_check,
            )
    except KeyboardInterrupt:
        print("\n[INFO] 已中断。下次重跑会自动从断点继续。")
        sys.exit(130)
    except (RuntimeError, ValueError) as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        print(
            "\n[HINT] 最稳的方式: pip install -U huggingface_hub\n"
            "       然后重跑本脚本；或直接:\n"
            "       huggingface-cli download bop-benchmark/ycbv "
            "--repo-type=dataset --local-dir ./data/ycb-video/\n"
        )
        sys.exit(1)

    print("\n[INFO] All done.")


if __name__ == "__main__":
    main()
