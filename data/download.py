from __future__ import annotations

import argparse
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
    "bop-base": ("metadata, JSON files, and evaluation lists only", 1),
    "bop-models": ("3D object models", 500),
    "bop-test-all": ("full official RGB-D test scenes", 3500),
    "bop-test-bop19": ("smaller BOP19 RGB-D test subset", 1000),
    "bop-train-pbr": ("synthetic PBR training images", 21000),
    "bop-train-real-zip": ("real training split archive part 1", 40000),
    "bop-train-real-z01": ("real training split archive part 2", 35000),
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
    "train-yolo": "models + test_all + train_pbr",
    "full": "base + models + test_all + train_pbr + train_real split archives",
    "demo": "test_all only",
    "demo-small": "BOP19 test subset only",
    "metadata-only": "metadata only",
    "train-real": "real training split archives only",
}


def fmt_size(mb: float) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb:.0f} MB"


def is_zip_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with path.open("rb") as f:
        return f.read(2) == b"PK"


def disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    _, _, free = shutil.disk_usage(path)
    return free / (1024**3)


def estimate_total_mb(parts: list[str]) -> int:
    return sum(BOP_YCBV_PARTS_DOC.get(part, ("", 0))[1] for part in parts)


def print_sizes() -> None:
    print("Parts:")
    for key, (doc, mb) in BOP_YCBV_PARTS_DOC.items():
        print(f"  {key:<24} {fmt_size(mb):>10}  {doc}")
    print("\nPresets:")
    for preset, parts in PRESETS.items():
        print(f"  {preset:<16} {fmt_size(estimate_total_mb(parts)):>10}  {PRESET_DOC[preset]}")


def print_list_parts() -> None:
    for key, (doc, mb) in BOP_YCBV_PARTS_DOC.items():
        print(f"{key} [{fmt_size(mb)}]")
        print(f"  {doc}")
        print(f"  {BOP_YCBV_PARTS[key]}\n")


def has_huggingface_hub() -> bool:
    try:
        import huggingface_hub  # noqa: F401

        return True
    except ImportError:
        return False


def filename_from_url(url: str) -> str:
    return url.rsplit("/", 1)[-1]


def download_with_hf(filename: str, output_dir: Path, workers: int = 4, max_retries: int = 5) -> Path:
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
        except (HfHubHTTPError, OSError, ConnectionError) as err:
            last_err = err
            wait = min(60, 2**attempt)
            print(f"[WARN] Hugging Face download failed ({attempt}/{max_retries}): {err}")
            print(f"[INFO] Retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Hugging Face download failed for {filename}: {last_err}")


def download_with_urllib_resume(url: str, dest: Path, chunk_size: int = 1024 * 1024, max_retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        existing = dest.stat().st_size if dest.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0 RoboPerception-downloader"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                total_hdr = resp.headers.get("Content-Length")
                total_n = existing + int(total_hdr) if total_hdr else None
                mode = "ab" if resp.status == 206 else "wb"
                if mode == "wb":
                    existing = 0

                done = existing
                print(f"[INFO] Downloading {dest.name} from {done / (1024**2):.1f} MB")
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
                            print(f"       {done / (1024**2):.0f}/{total_n / (1024**2):.0f} MB ({pct:.1f}%)")
                            last_print = done
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last_err = err
            wait = min(60, 2**attempt)
            print(f"[WARN] urllib download failed ({attempt}/{max_retries}): {err}")
            print(f"[INFO] Retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"urllib download failed for {url}: {last_err}")


def extract_zip(zip_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting {zip_path.name} -> {output_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Zip CRC check failed at entry: {bad}")
        zf.extractall(output_dir)
    print("[INFO] Extract done")


def has_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def extract_split_zip(primary_zip: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sibling_z01 = primary_zip.with_suffix(".z01")
    if not sibling_z01.exists():
        print(f"[WARN] Missing split archive part: {sibling_z01.name}")
        return

    if has_cmd("7z"):
        exe = "7z"
    elif has_cmd("7z.exe"):
        exe = "7z.exe"
    else:
        print("[WARN] 7-Zip CLI was not found; extract this split archive manually")
        return

    subprocess.run([exe, "x", str(primary_zip), f"-o{output_dir}", "-y"], check=True)
    print("[INFO] Split zip extract done")


def download_part(part_key: str, output_dir: Path, extract: bool, workers: int, force_urllib: bool) -> Path:
    if part_key not in BOP_YCBV_PARTS:
        raise ValueError(f"Unknown part '{part_key}'. Choose one of: {', '.join(BOP_YCBV_PARTS)}")

    url = BOP_YCBV_PARTS[part_key]
    filename = filename_from_url(url)
    target = output_dir / filename

    if target.exists():
        size = target.stat().st_size
        if target.suffix.lower() == ".z01":
            print(f"[INFO] {filename} already exists ({size / (1024**2):.1f} MB)")
        elif is_zip_file(target):
            print(f"[INFO] {filename} already exists and looks valid")
        else:
            print(f"[WARN] {filename} exists but is not a valid zip; re-downloading")
            target.unlink()

    if not target.exists():
        if not force_urllib and has_huggingface_hub():
            try:
                download_with_hf(filename, output_dir, workers=workers)
            except Exception as err:
                print(f"[WARN] Falling back to urllib: {err}")
                download_with_urllib_resume(url, target)
        else:
            download_with_urllib_resume(url, target)

    if target.suffix.lower() == ".zip" and not is_zip_file(target):
        raise RuntimeError(f"Downloaded file is not a valid zip: {target}")

    if not extract:
        return target
    if target.suffix.lower() == ".z01":
        return target
    if target.stem == "ycbv_train_real":
        sibling = output_dir / "ycbv_train_real.z01"
        if sibling.exists():
            extract_split_zip(target, output_dir / target.stem)
        else:
            print("[INFO] Waiting for ycbv_train_real.z01 before extracting the split archive")
        return target

    extract_zip(target, output_dir / target.stem)
    return target


def verify_all_zips(output_dir: Path) -> int:
    bad = 0
    for zip_path in sorted(output_dir.glob("ycbv_*.zip")):
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                result = zf.testzip()
            if result is None:
                print(f"[OK] {zip_path.name}")
            else:
                bad += 1
                print(f"[BAD] {zip_path.name}: first bad entry {result}")
        except zipfile.BadZipFile as err:
            bad += 1
            print(f"[BAD] {zip_path.name}: {err}")
    if bad == 0:
        print("[INFO] All zip files passed validation")
    else:
        print(f"[WARN] {bad} zip file(s) failed validation")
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
        raise ValueError(f"Unknown preset '{preset}'. Choose one of: {', '.join(PRESETS)}")

    parts = PRESETS[preset]
    need_mb = estimate_total_mb(parts)
    print(f"[INFO] Preset: {preset} -> {parts}")
    print(f"[INFO] Estimated download size: {fmt_size(need_mb)}")

    if not skip_space_check:
        free = disk_free_gb(output_dir)
        budget = (need_mb / 1024) * 2
        print(f"[INFO] Free space: {free:.1f} GB; estimated download + extract budget: {budget:.1f} GB")
        if free < budget:
            response = input("[WARN] Disk space may be insufficient. Continue? (y/N) ").strip().lower()
            if response != "y":
                print("[INFO] Cancelled")
                return

    for key in parts:
        download_part(key, output_dir, extract=extract, workers=workers, force_urllib=force_urllib)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download BOP YCB-V data")
    parser.add_argument("--output", type=str, default="data/ycb-video", help="Output directory")
    parser.add_argument("--preset", type=str, default="train-yolo", choices=list(PRESETS.keys()))
    parser.add_argument("--source", type=str, default=None, choices=list(BOP_YCBV_PARTS.keys()))
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force-urllib", action="store_true")
    parser.add_argument("--skip-space-check", action="store_true")
    parser.add_argument("--zip-only", type=str, default=None, metavar="PATH")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--list-parts", action="store_true")
    parser.add_argument("--sizes", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.sizes:
        print_sizes()
        return
    if args.list_parts:
        print_list_parts()
        return

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.verify:
        sys.exit(1 if verify_all_zips(output_dir) else 0)

    if args.zip_only:
        zip_path = Path(args.zip_only)
        if not zip_path.is_file():
            sys.exit(f"[ERROR] File not found: {zip_path}")
        if zip_path.stem == "ycbv_train_real" and zip_path.suffix.lower() == ".zip":
            extract_split_zip(zip_path, output_dir / zip_path.stem)
        else:
            if not is_zip_file(zip_path):
                sys.exit(f"[ERROR] Not a valid zip: {zip_path}")
            extract_zip(zip_path, output_dir / zip_path.stem)
        return

    try:
        if args.source is not None:
            download_part(
                args.source,
                output_dir,
                extract=not args.no_extract,
                workers=args.workers,
                force_urllib=args.force_urllib,
            )
        else:
            download_preset(
                args.preset,
                output_dir,
                extract=not args.no_extract,
                workers=args.workers,
                force_urllib=args.force_urllib,
                skip_space_check=args.skip_space_check,
            )
    except KeyboardInterrupt:
        print("[INFO] Interrupted; rerun the command to resume")
        sys.exit(130)
    except (RuntimeError, ValueError) as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)

    print("[INFO] All done")


if __name__ == "__main__":
    main()
