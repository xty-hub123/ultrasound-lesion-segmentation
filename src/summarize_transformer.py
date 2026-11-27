"""汇总 Transformer 瓶颈实验：测试集指标 + 参数量 + 训练耗时。

用法:
    python src/summarize_transformer.py

读取:
    outputs/metrics/{tag}_test_summary.json
    outputs/logs/{tag}.csv
    outputs/checkpoints/{tag}_best.pth
输出:
    outputs/metrics/transformer_comparison_table.md
    outputs/metrics/transformer_comparison.json
"""
import csv
import json
from pathlib import Path

import torch

from models import build_model_from_args

METRIC_KEYS = ["dice", "iou", "se", "sp", "acc", "hd95"]

# (数据集, 展示名, 标签, 是否与 U-Net 计算 ΔDice)
EXPERIMENTS = [
    ("BUSI", "U-Net", "unet_busi", False),
    ("BUSI", "Attention U-Net", "attunet_busi", False),
    ("BUSI", "T-UNet", "tunet_busi", True),
    ("TN3K", "U-Net", "unet_tn3k", False),
    ("TN3K", "Attention U-Net", "attunet_tn3k", False),
    ("TN3K", "T-UNet", "tunet_tn3k", True),
    ("TN3K", "T-UNet 1 层", "tunet1l_tn3k", True),
    ("TN3K", "T-UNet 4 层", "tunet4l_tn3k", True),
    ("TN3K", "T-UNet 无位置编码", "tunetnopos_tn3k", True),
    ("TN3K", "卷积容量对照", "convcap_tn3k", True),
]


def load_summary(tag: str):
    path = Path("outputs/metrics") / f"{tag}_test_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def model_params_m(tag: str):
    path = Path("outputs/checkpoints") / f"{tag}_best.pth"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model_from_args(ckpt["args"])
    return sum(p.numel() for p in model.parameters()) / 1e6


def train_stats(tag: str):
    path = Path("outputs/logs") / f"{tag}.csv"
    if not path.exists():
        return None, None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None
    total_min = sum(float(r["sec"]) for r in rows) / 60.0
    return len(rows), total_min


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def main():
    summaries = {}
    for _, _, tag, _ in EXPERIMENTS:
        s = load_summary(tag)
        if s is not None:
            summaries[tag] = s

    # 主表：所有实验
    header = (
        "| 数据集 | 模型 | Dice | ΔDice | IoU | SE | SP | ACC | HD95 | "
        "参数量(M) | epochs | 训练(min) |"
    )
    lines = [header, "|" + "---|" * 12]
    records = []
    missing = []
    for ds, name, tag, report_delta in EXPERIMENTS:
        s = summaries.get(tag)
        if s is None:
            missing.append(tag)
            lines.append(f"| {ds} | {name} | — | — | — | — | — | — | — | — | — | — |")
            continue
        base = summaries.get(f"unet_{ds.lower()}")
        delta = None
        if report_delta and base is not None:
            delta = s["dice"]["mean"] - base["dice"]["mean"]
        params = model_params_m(tag)
        epochs, minutes = train_stats(tag)
        cells = " | ".join(fmt(s[k]["mean"]) for k in METRIC_KEYS)
        lines.append(
            f"| {ds} | {name} | {fmt(s['dice']['mean'])} | {fmt(delta, 4)} | "
            f"{fmt(s['iou']['mean'])} | {fmt(s['se']['mean'])} | {fmt(s['sp']['mean'])} | "
            f"{fmt(s['acc']['mean'])} | {fmt(s['hd95']['mean'], 2)} | "
            f"{fmt(params, 2)} | {epochs if epochs is not None else '—'} | "
            f"{fmt(minutes, 1)} |"
        )
        records.append(
            {
                "dataset": ds,
                "name": name,
                "tag": tag,
                "dice": s["dice"]["mean"],
                "dice_std": s["dice"]["std"],
                "delta_dice_vs_unet": delta,
                "iou": s["iou"]["mean"],
                "se": s["se"]["mean"],
                "sp": s["sp"]["mean"],
                "acc": s["acc"]["mean"],
                "hd95": s["hd95"]["mean"],
                "hd95_std": s["hd95"]["std"],
                "params_m": params,
                "epochs": epochs,
                "train_min": minutes,
            }
        )

    table = "\n".join(lines)
    print(table)
    out_dir = Path("outputs/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "transformer_comparison_table.md").write_text(table + "\n", encoding="utf-8")
    (out_dir / "transformer_comparison.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n已保存: {out_dir / 'transformer_comparison_table.md'}")
    print(f"已保存: {out_dir / 'transformer_comparison.json'}")
    if missing:
        print("\n以下实验尚未完成:")
        for tag in missing:
            print(" -", tag)


if __name__ == "__main__":
    main()
