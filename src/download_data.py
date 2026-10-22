#!/usr/bin/env python3
"""下载并准备 BUSI / TN3K 两个公开超声数据集。

原始 zip 体积较大（BUSI 约 196MB、TN3K 约 118MB），且属于第三方公开数据，
因此不直接托管在本仓库中。本脚本从公开镜像下载、校验 SHA256 后解压到
项目约定的 data/ 目录结构。

数据来源与引用：
- BUSI: Al-Dhabyani et al., "Dataset of breast ultrasound images",
  Data in Brief, 2020. 本脚本使用 ModelScope 镜像 yurkie/busi
  （该镜像页面标注 Apache License 2.0）。
- TN3K: Gong et al., "Thyroid Nodule Segmentation via Thyroid Region Prior
  Guided Feature Enhancement Network", ISBI 2021. 本脚本使用
  HuggingFace 镜像 us-segmentator/us-segmentation-dataset。
  该数据集为公开研究数据，使用请遵循原作者/原数据集的使用条款。

用法：
    python src/download_data.py --dataset all
    python src/download_data.py --dataset busi
    python src/download_data.py --dataset all --check
    python src/download_data.py --dataset all --force   # 强制重新解压
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
CHUNK = 1024 * 1024  # 1 MB
REPORT_EVERY = 16 * 1024 * 1024  # 16 MB


@dataclass(frozen=True)
class Dataset:
    key: str
    name: str
    url: str
    zip_name: str
    size: int
    sha256: str
    extract_subdir: str
    sentinel: str


DATASETS = {
    "busi": Dataset(
        key="busi",
        name="BUSI 乳腺超声",
        url=(
            "https://modelscope.cn/api/v1/datasets/yurkie/busi/repo"
            "?Revision=master&FilePath=Dataset_BUSI.zip"
        ),
        zip_name="Dataset_BUSI.zip",
        size=205_873_341,
        sha256="b2ce09f6063a31a73f628b6a6ee1245187cbaec225e93e563735691d68654de7",
        extract_subdir="BUSI",
        sentinel="Dataset_BUSI_with_GT",
    ),
    "tn3k": Dataset(
        key="tn3k",
        name="TN3K 甲状腺超声",
        url=(
            "https://hf-mirror.com/datasets/us-segmentator/us-segmentation-dataset"
            "/resolve/main/zips/Thyroid/ThyroidNodule-TN3K.zip"
        ),
        zip_name="ThyroidNodule-TN3K.zip",
        size=123_272_953,
        sha256="8b077088b8a842f29f6143ae278d823122c78d066f86bb5fff0201541c94b5f3",
        extract_subdir="TN3K",
        sentinel="ThyroidNodule-TN3K",
    ),
}


def human_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_size: int) -> None:
    """流式下载到 dest.part，完成后原子重命名。"""
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; ultrasound-seg-data-downloader/1.0)",
            "Accept": "*/*",
        },
    )
    print(f"  下载: {url}")
    t0 = time.time()
    received = 0
    last_report = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or expected_size)
            print(f"  文件大小: {human_size(total)}")
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                received += len(block)
                if received - last_report >= REPORT_EVERY:
                    elapsed = max(time.time() - t0, 1e-9)
                    pct = received / total * 100 if total else 0
                    print(
                        f"  ... {human_size(received)} / {human_size(total)} "
                        f"({pct:.0f}%, {received / elapsed / 1e6:.2f} MB/s)",
                        flush=True,
                    )
                    last_report = received
        if expected_size and received != expected_size:
            raise RuntimeError(
                f"下载大小不符: 期望 {expected_size} 字节，实际 {received} 字节"
            )
        part.replace(dest)
        print(f"  完成: {human_size(received)}，用时 {time.time() - t0:.0f}s")
    except BaseException:
        if part.exists():
            part.unlink()
        raise


def safe_extract(zip_path: Path, target: Path) -> None:
    """解压并防止 zip-slip 路径穿越。"""
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            out = (target / member.filename).resolve()
            if out != target and target not in out.parents:
                raise RuntimeError(f"压缩包包含非法路径: {member.filename}")
        zf.extractall(target)


def prepare_one(ds: Dataset, data_root: Path, check_only: bool, no_extract: bool,
                force: bool) -> bool:
    print(f"\n== {ds.name} ==")
    downloads = data_root / "downloads"
    zip_path = downloads / ds.zip_name
    extract_dir = data_root / ds.extract_subdir
    sentinel = extract_dir / ds.sentinel

    zip_ok = False
    if zip_path.exists():
        print(f"  已找到 {zip_path}，校验 SHA256 ...")
        actual = sha256_file(zip_path)
        if actual == ds.sha256:
            print("  SHA256 校验通过，跳过下载。")
            zip_ok = True
        else:
            print(f"  SHA256 不匹配（实际 {actual}），将重新下载。")
            if check_only:
                return False
            zip_path.unlink()

    extract_ok = sentinel.exists()

    if check_only:
        if zip_ok:
            print(f"  压缩包: OK ({human_size(zip_path.stat().st_size)})")
        else:
            print("  压缩包: 缺失")
        print(f"  解压目录: {'OK' if extract_ok else '缺失'} ({extract_dir})")
        return zip_ok or extract_ok

    if not zip_ok:
        downloads.mkdir(parents=True, exist_ok=True)
        download(ds.url, zip_path, ds.size)
        actual = sha256_file(zip_path)
        if actual != ds.sha256:
            zip_path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 校验失败：期望 {ds.sha256}，实际 {actual}")
        print("  SHA256 校验通过。")

    if no_extract:
        print(f"  已跳过解压（--no-extract）。压缩包: {zip_path}")
        return True

    if extract_ok and not force:
        print(f"  解压目录已存在，跳过解压（--force 可强制重解压）: {extract_dir}")
        return True

    if extract_dir.exists():
        if sentinel.exists() and not force:
            print(f"  解压目录已存在，跳过: {extract_dir}")
            return True
        print(f"  清理旧目录后重新解压: {extract_dir}")
        shutil.rmtree(extract_dir)

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"  解压到: {extract_dir} ...")
    safe_extract(zip_path, extract_dir)
    if not sentinel.exists():
        raise RuntimeError(f"解压完成但未找到预期目录: {sentinel}")
    print(f"  解压完成: {sentinel}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="下载并准备 BUSI / TN3K 数据集（SHA256 校验 + 自动解压）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python src/download_data.py --dataset all\n"
            "  python src/download_data.py --dataset all --check\n"
            "  python src/download_data.py --dataset busi --no-extract\n"
        ),
    )
    parser.add_argument("--dataset", choices=["busi", "tn3k", "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help=f"数据根目录（默认: {DEFAULT_DATA_ROOT}）")
    parser.add_argument("--check", action="store_true",
                        help="只检查本地压缩包/解压目录，不下载、不解压")
    parser.add_argument("--no-extract", action="store_true",
                        help="只下载并校验，不解压")
    parser.add_argument("--force", action="store_true",
                        help="即使已解压也强制重新解压（会删除对应子目录后重建）")
    args = parser.parse_args()

    keys = ["busi", "tn3k"] if args.dataset == "all" else [args.dataset]
    data_root = args.data_root.resolve()
    if not args.check:
        data_root.mkdir(parents=True, exist_ok=True)

    ok = True
    for key in keys:
        try:
            ok = prepare_one(DATASETS[key], data_root, args.check, args.no_extract,
                             args.force) and ok
        except KeyboardInterrupt:
            print("\n已中断。", file=sys.stderr)
            return 130
        except Exception as exc:
            print(f"  [失败] {type(exc).__name__}: {exc}", file=sys.stderr)
            ok = False

    print("\n== 汇总 ==")
    for key in keys:
        ds = DATASETS[key]
        extract_dir = data_root / ds.extract_subdir
        print(f"  {ds.name}: {extract_dir}")
    print(f"  划分文件: {data_root / 'splits'}（已随仓库提供）")
    if not ok:
        print("\n有数据集未准备完成，请检查上面的错误信息。", file=sys.stderr)
        return 1
    print("\n全部就绪。可运行:")
    print("  python3 src/train.py --dataset busi --model unet")
    print("  python3 src/train.py --dataset tn3k --model attunet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
