"""生成 Transformer 瓶颈实验的报告图（架构、主结果、消融、训练曲线）。

用法:
    python src/make_figures_transformer.py

输出到 outputs/figures/:
    transformer_architecture.png
    transformer_main_results.png
    transformer_ablation.png
    transformer_training_curves.png
    transformer_ablation_curves.png
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("outputs/figures")
METRICS = Path("outputs/metrics")
LOGS = Path("outputs/logs")

# 莫兰迪配色
C_BLUE = "#8FA3B8"
C_GREEN = "#9DB5A4"
C_MAUVE = "#B7A3B6"
C_ORANGE = "#D8A48F"
C_GRAY = "#8A8A8A"
C_LIGHT = "#E8EAEC"
C_TEXT = "#333333"


def setup_cjk_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "WenQuanYi Zen Hei"):
        if cand in names:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#B8B8B8"
    plt.rcParams["axes.labelcolor"] = C_TEXT
    plt.rcParams["xtick.color"] = C_TEXT
    plt.rcParams["ytick.color"] = C_TEXT
    plt.rcParams["text.color"] = C_TEXT


setup_cjk_font()


def rounded_box(ax, x, y, w, h, text, fc, ec="none", fontsize=9, text_color="white"):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.0, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, zorder=3)


def arrow(ax, x1, y1, x2, y2, color=C_GRAY, style="-|>", lw=1.2, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
            linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
        )
    )


def draw_architecture():
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 6.7)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # 输入 / 输出
    ax.text(0.15, 5.75, "输入\n256×256×3", ha="left", va="center", fontsize=10, color=C_TEXT)
    arrow(ax, 0.95, 5.75, 1.25, 5.75)
    ax.text(8.55, 5.75, "输出\n256×256×1", ha="left", va="center", fontsize=10, color=C_TEXT)
    arrow(ax, 8.2, 5.75, 8.5, 5.75)

    # 编码器（左）
    enc = [
        (5.35, "64 · 256²", 1.0),
        (4.15, "128 · 128²", 0.9),
        (2.95, "256 · 64²", 0.8),
        (1.75, "512 · 32²", 0.7),
    ]
    ex, ew = 1.35, 1.55
    for y, label, h in enc:
        rounded_box(ax, ex, y, ew, h, label, C_BLUE, fontsize=9)
    for (y1, _, h1), (y2, _, _) in zip(enc[:-1], enc[1:]):
        arrow(ax, ex + ew / 2, y1, ex + ew / 2, y2 + h1 + 0.02)

    # 瓶颈（下中）
    bx, by, bw, bh = 3.65, 0.42, 2.55, 1.05
    rounded_box(
        ax, bx, by, bw, bh,
        "Transformer Encoder ×2\n16×16 = 256 tokens\n2D 位置编码 + 4 头自注意力",
        C_MAUVE, fontsize=9,
    )
    arrow(ax, ex + ew / 2, enc[-1][0], bx + 0.35, by + bh)
    ax.text(3.0, 0.98, "1/16 瓶颈", ha="center", va="bottom", fontsize=9, color="#7A6F7A")

    # 解码器（右）
    dec = [
        (1.75, "512 · 32²", 0.7),
        (2.95, "256 · 64²", 0.8),
        (4.15, "128 · 128²", 0.9),
        (5.35, "64 · 256²", 1.0),
    ]
    dx, dw = 6.55, 1.55
    for y, label, h in dec:
        rounded_box(ax, dx, y, dw, h, label, C_GREEN, fontsize=9)
    for (y1, _, h1), (y2, _, _) in zip(dec[:-1], dec[1:]):
        arrow(ax, dx + dw / 2, y1 + h1, dx + dw / 2, y2 + 0.02)
    arrow(ax, bx + bw - 0.25, by + bh, dx + dw / 2 - 0.35, dec[0][0])
    arrow(ax, dx + dw / 2, dec[-1][0] + dec[-1][2], 8.5, 5.75)

    # 跳跃连接（编码器顶层对解码器顶层，逐层水平对应）
    for (y, _, h), (dy, _, _) in zip(enc, reversed(dec)):
        arrow(ax, ex + ew, y + h / 2, dx, dy + h / 2, color="#A9A9A9", lw=1.1, rad=-0.10)
    ax.text(4.95, 5.95, "跳跃连接", ha="center", va="bottom", fontsize=8.5, color="#777777")

    # 说明
    ax.text(
        5.2, 6.52,
        "唯一改动：在 1/16 瓶颈增加 Transformer Encoder 残差分支；编码器/解码器与 U-Net 完全一致",
        ha="center", va="top", fontsize=10.5, color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F5F6", edgecolor="#D5D8DB"),
    )
    ax.text(5.2, 0.12, "残差相加：x + Transformer(x)", ha="center", va="bottom",
            fontsize=9, color="#7A6F7A")

    fig.tight_layout()
    path = OUT / "transformer_architecture.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def load_comparison():
    path = METRICS / "transformer_comparison.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def draw_main_results():
    records = load_comparison()
    if not records:
        print("skip main results: no comparison json")
        return
    datasets = ["BUSI", "TN3K"]
    models = [("U-Net", C_BLUE), ("Attention U-Net", C_GREEN), ("T-UNet", C_MAUVE)]
    metrics = [("dice", "Dice ↑"), ("hd95", "HD95 (px) ↓")]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, (key, ylabel) in zip(axes, metrics):
        x = np.arange(len(datasets))
        width = 0.24
        for i, (name, color) in enumerate(models):
            # 按 (数据集, 模型) 取值：同名模型在两个数据集中各有一条记录
            vals, errs = [], []
            for ds in datasets:
                match = [r for r in records if r["dataset"] == ds and r["name"] == name]
                if match:
                    r = match[0]
                    vals.append(r[key])
                    errs.append(r.get(f"{key}_std", 0.0))
                else:
                    vals.append(0.0)
                    errs.append(0.0)
            vals_arr = np.asarray(vals, dtype=float)
            errs_arr = np.asarray(errs, dtype=float)
            lower = np.minimum(errs_arr, vals_arr)  # 避免误差棒越过 0
            bars = ax.bar(x + (i - 1) * width, vals_arr, width,
                          yerr=np.vstack([lower, errs_arr]),
                          color=color, edgecolor="white", linewidth=0.8,
                          capsize=3, error_kw={"elinewidth": 0.9, "ecolor": "#777777"},
                          label=name)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                            ha="center", va="bottom", fontsize=7.5, color=C_TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=11)
        ax.grid(axis="y", color="#E5E7E9", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.16), fontsize=8.5)
    fig.suptitle("主实验结果：Transformer 瓶颈 vs CNN 基线（测试集）", fontsize=13, y=1.02)
    fig.tight_layout()
    path = OUT / "transformer_main_results.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def draw_ablation():
    records = load_comparison()
    if not records:
        print("skip ablation: no comparison json")
        return
    names = ["U-Net", "T-UNet", "T-UNet 1 层", "T-UNet 4 层", "T-UNet 无位置编码", "卷积容量对照"]
    colors = [C_BLUE, C_MAUVE, "#CBBCC9", "#A98FA7", "#D3C5D2", C_ORANGE]
    metrics = [("dice", "Dice ↑"), ("hd95", "HD95 (px) ↓")]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(names))
    for ax, (key, ylabel) in zip(axes, metrics):
        vals, errs = [], []
        for name in names:
            match = [r for r in records if r["dataset"] == "TN3K" and r["name"] == name]
            if match:
                vals.append(match[0][key])
                errs.append(match[0].get(f"{key}_std", 0.0))
            else:
                vals.append(0.0)
                errs.append(0.0)
        vals_arr = np.asarray(vals, dtype=float)
        errs_arr = np.asarray(errs, dtype=float)
        lower = np.minimum(errs_arr, vals_arr)
        bars = ax.bar(x, vals_arr, 0.62, yerr=np.vstack([lower, errs_arr]),
                      color=colors, edgecolor="white", linewidth=0.8, capsize=3,
                      error_kw={"elinewidth": 0.9, "ecolor": "#777777"})
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.5, color=C_TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=11)
        ax.grid(axis="y", color="#E5E7E9", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle("TN3K 消融：深度、位置编码与参数匹配卷积对照", fontsize=13, y=1.02)
    fig.tight_layout()
    path = OUT / "transformer_ablation.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def read_log(tag):
    path = LOGS / f"{tag}.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return {
        "epoch": np.array([int(r["epoch"]) for r in rows]),
        "val_dice": np.array([float(r["val_dice"]) for r in rows]),
    }


def draw_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, ds, title in zip(axes, ["busi", "tn3k"], ["BUSI", "TN3K"]):
        for tag, label, color in [
            (f"unet_{ds}", "U-Net", C_BLUE),
            (f"tunet_{ds}", "T-UNet", C_MAUVE),
        ]:
            log = read_log(tag)
            if log is None:
                continue
            ax.plot(log["epoch"], log["val_dice"], color=color, linewidth=1.6, label=label)
            i = int(np.argmax(log["val_dice"]))
            ax.scatter(log["epoch"][i], log["val_dice"][i], color=color, s=18, zorder=3)
            ax.annotate(f"{log['val_dice'][i]:.3f}", (log["epoch"][i], log["val_dice"][i]),
                        textcoords="offset points", xytext=(4, 6), fontsize=7.5, color=color)
        ax.set_xlabel("epoch", fontsize=10)
        ax.set_ylabel("验证集 Dice", fontsize=10)
        ax.set_title(f"{title} 验证集 Dice", fontsize=11)
        ax.grid(color="#E5E7E9", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    path = OUT / "transformer_training_curves.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def draw_ablation_curves():
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    variants = [
        ("tunet_tn3k", "T-UNet 2 层", C_MAUVE),
        ("tunet1l_tn3k", "T-UNet 1 层", "#CBBCC9"),
        ("tunet4l_tn3k", "T-UNet 4 层", "#A98FA7"),
        ("tunetnopos_tn3k", "无位置编码", "#D3C5D2"),
        ("convcap_tn3k", "卷积容量对照", C_ORANGE),
    ]
    for tag, label, color in variants:
        log = read_log(tag)
        if log is None:
            continue
        ax.plot(log["epoch"], log["val_dice"], color=color, linewidth=1.5, label=label)
    ax.set_xlabel("epoch", fontsize=10)
    ax.set_ylabel("验证集 Dice", fontsize=10)
    ax.set_title("TN3K 消融：验证集 Dice 曲线", fontsize=11)
    ax.grid(color="#E5E7E9", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    path = OUT / "transformer_ablation_curves.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    draw_architecture()
    draw_main_results()
    draw_ablation()
    draw_training_curves()
    draw_ablation_curves()


if __name__ == "__main__":
    main()
