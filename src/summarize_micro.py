"""汇总微单元 5 组下游对照：主表、配对统计、病灶面积分组与图表。

输入:
    outputs/micro/metrics/micro_{cond}_s{seed}_test_summary.json
    outputs/micro/metrics/micro_{cond}_s{seed}_test_per_image.csv
    outputs/micro/logs/micro_{cond}_s{seed}.csv

输出:
    outputs/micro/metrics/micro_comparison.json
    outputs/micro/metrics/micro_comparison_table.md
    outputs/micro/figures/micro_main_results.png
    outputs/micro/figures/micro_delta_vs_controls.png
    outputs/micro/figures/micro_per_image_delta.png
    outputs/micro/figures/micro_training_curves.png
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
MICRO = ROOT / "outputs" / "micro"
MET = MICRO / "metrics"
FIG = MICRO / "figures"
DATA = ROOT / "data"
SEEDS = (42, 43, 44)
CONDS = [
    ("real", "真实数据（基线）", 517, "#7C8B99"),
    ("real_repeat2", "真实×2（重复采样）", 1034, "#A8A29A"),
    ("real_synth517", "真实+合成 517", 1034, "#7E9A88"),
    ("real_synth1034", "真实+合成 1034", 1551, "#9A8A9E"),
    ("synth517", "仅合成 517", 517, "#C08A7E"),
]
METRICS = ("dice", "iou", "se", "sp", "acc", "hd95")


def setup_cjk_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "WenQuanYi Zen Hei"):
        if cand in names:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False


setup_cjk_font()


def tag(cond, seed):
    return f"micro_{cond}_s{seed}"


def load_summary(cond, seed):
    p = MET / f"{tag(cond, seed)}_test_summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_per_image(cond, seed):
    p = MET / f"{tag(cond, seed)}_test_per_image.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    return {r["name"]: {k: float(r[k]) for k in METRICS} for r in rows}


def load_curve(cond, seed):
    p = MICRO / "logs" / f"{tag(cond, seed)}.csv"
    if not p.exists():
        return None
    return list(csv.DictReader(open(p, encoding="utf-8")))


def bootstrap_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def test_area_fractions():
    lines = [ln for ln in (DATA / "splits" / "busi_test.txt").read_text().splitlines() if ln.strip()]
    areas = {}
    for ln in lines:
        img_rel, masks_rel = ln.split("\t")
        name = Path(img_rel).stem
        ms = [np.array(Image.open(DATA / r).convert("L")) for r in masks_rel.split(",")]
        m = np.maximum.reduce(ms) if len(ms) > 1 else ms[0]
        areas[name] = float((m > 127).mean())
    return areas


def main():
    FIG.mkdir(parents=True, exist_ok=True)

    # 检查完整性
    missing = []
    for cond, _, _, _ in CONDS:
        for s in SEEDS:
            if load_summary(cond, s) is None:
                missing.append(tag(cond, s))
    if missing:
        print("缺少以下评估结果，先跑完微实验：")
        for m in missing:
            print(" -", m)
        return

    # 1) 主表：种子均值/标准差
    table = {}
    for cond, label, n_epoch, _ in CONDS:
        vals = {k: [] for k in METRICS}
        for s in SEEDS:
            sm = load_summary(cond, s)
            for k in METRICS:
                vals[k].append(sm[k]["mean"])
        table[cond] = {
            "label": label,
            "samples_per_epoch": n_epoch,
            **{k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for k, v in vals.items()},
            "seeds": {k: [float(x) for x in v] for k, v in vals.items()},
        }

    # 2) 逐图配对（按 name 对齐）
    per_image = {}
    for cond, _, _, _ in CONDS:
        per_image[cond] = {s: load_per_image(cond, s) for s in SEEDS}
    names = sorted(per_image["real"][42].keys())
    pooled = {
        cond: {k: np.mean([np.array([per_image[cond][s][n][k] for n in names]) for s in SEEDS], axis=0)
               for k in METRICS}
        for cond, _, _, _ in CONDS
    }

    # 3) 逐种子 ΔDice 与合并配对检验
    deltas = {}
    for cond, _, _, _ in CONDS:
        if cond == "real":
            continue
        d_vs_real, d_vs_repeat = [], []
        for s in SEEDS:
            a = per_image[cond][s]
            b = per_image["real"][s]
            c = per_image["real_repeat2"][s]
            d_vs_real.append(float(np.mean([a[n]["dice"] - b[n]["dice"] for n in names])))
            d_vs_repeat.append(float(np.mean([a[n]["dice"] - c[n]["dice"] for n in names])))
        for key, ref in (("vs_real", "real"), ("vs_repeat2", "real_repeat2")):
            d = pooled[cond]["dice"] - pooled[ref]["dice"]
            try:
                p = float(wilcoxon(d).pvalue)
            except ValueError:
                p = float("nan")
            ci = bootstrap_ci(d, seed=123)
            deltas.setdefault(cond, {})[key] = {
                "per_seed_mean_delta": (d_vs_real if key == "vs_real" else d_vs_repeat),
                "per_seed_positive": int(sum(x > 0 for x in (d_vs_real if key == "vs_real" else d_vs_repeat))),
                "pooled_mean_delta": float(d.mean()),
                "pooled_median_delta": float(np.median(d)),
                "bootstrap_95ci": ci,
                "wilcoxon_p": p,
            }

    # 4) 病灶面积分组（按测试集面积四分位）
    areas = test_area_fractions()
    area_vals = np.array([areas[n] for n in names])
    q = np.quantile(area_vals, [0.25, 0.5, 0.75])
    groups = {
        "Q1 (最小 25%)": area_vals <= q[0],
        "Q2": (area_vals > q[0]) & (area_vals <= q[1]),
        "Q3": (area_vals > q[1]) & (area_vals <= q[2]),
        "Q4 (最大 25%)": area_vals > q[2],
    }
    area_delta = {}
    for cond, _, _, _ in CONDS:
        if cond == "real":
            continue
        d = pooled[cond]["dice"] - pooled["real_repeat2"]["dice"]
        area_delta[cond] = {}
        for gname, mask in groups.items():
            area_delta[cond][gname] = {
                "n": int(mask.sum()),
                "mean_delta_vs_repeat2": float(d[mask].mean()) if mask.any() else float("nan"),
            }

    result = {
        "conditions": table,
        "paired_delta_dice": deltas,
        "area_groups": {"quantiles": [float(x) for x in q], "delta_vs_repeat2": area_delta},
        "seeds": list(SEEDS),
        "n_test": len(names),
    }
    (MET / "micro_comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # markdown 表
    lines = [
        "| 条件 | 样本/epoch | Dice | IoU | HD95 | ΔDice vs 真实 | ΔDice vs 重复 | p (vs 重复) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cond, label, n_epoch, _ in CONDS:
        t = table[cond]
        if cond in ("real", "real_repeat2"):
            d1 = d2 = "—"
            p = "—"
        else:
            dd = deltas[cond]
            d1 = f"{dd['vs_real']['pooled_mean_delta']:+.4f}"
            d2 = f"{dd['vs_repeat2']['pooled_mean_delta']:+.4f}"
            p = f"{dd['vs_repeat2']['wilcoxon_p']:.4f}"
        lines.append(
            f"| {label} | {n_epoch} | {t['dice']['mean']:.4f}±{t['dice']['std']:.4f} | "
            f"{t['iou']['mean']:.4f} | {t['hd95']['mean']:.2f}±{t['hd95']['std']:.2f} | {d1} | {d2} | {p} |"
        )
    (MET / "micro_comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # 5) 图：主结果
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(CONDS))
    labels = [c[1] for c in CONDS]
    colors = [c[3] for c in CONDS]
    for ax, key, title in zip(axes, ("dice", "hd95"), ("测试集 Dice（越高越好）", "测试集 HD95（越低越好）")):
        means = [table[c[0]][key]["mean"] for c in CONDS]
        stds = [table[c[0]][key]["std"] for c in CONDS]
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="#5A5A5A", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        for b, m, s in zip(bars, means, stds):
            y = m + s + (0.012 if key == "dice" else 2.0)
            ax.text(b.get_x() + b.get_width() / 2, y, f"{m:.3f}" if key == "dice" else f"{m:.1f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, (max(np.array(means) + np.array(stds))) * (1.16 if key == "dice" else 1.10))
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "micro_main_results.png", dpi=200)
    plt.close(fig)

    # 6) 图：ΔDice vs 两个控制
    show = [c for c in CONDS if c[0] != "real"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(show))
    w = 0.34
    d_real = [deltas[c[0]]["vs_real"]["pooled_mean_delta"] for c in show]
    d_rep = [deltas[c[0]]["vs_repeat2"]["pooled_mean_delta"] for c in show]
    ax.bar(x - w / 2, d_real, w, label="相对真实基线", color="#8EA3B5", edgecolor="#5A5A5A", linewidth=0.5)
    ax.bar(x + w / 2, d_rep, w, label="相对等量重复采样", color="#C9A6A0", edgecolor="#5A5A5A", linewidth=0.5)
    for i, (a, b) in enumerate(zip(d_real, d_rep)):
        ax.text(i - w / 2, a, f"{a:+.3f}", ha="center", va="bottom" if a >= 0 else "top", fontsize=8)
        ax.text(i + w / 2, b, f"{b:+.3f}", ha="center", va="bottom" if b >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in show], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("ΔDice（合并逐图配对均值）")
    ax.set_title("生成数据是否超过“多看几遍真实数据”？", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "micro_delta_vs_controls.png", dpi=200)
    plt.close(fig)

    # 7) 图：逐图配对散点（seed 42）
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    base = np.array([per_image["real"][42][n]["dice"] for n in names])
    for ax, cond, title in zip(axes, ("real_repeat2", "real_synth517"),
                               ("真实 vs 真实×2", "真实 vs 真实+合成 517")):
        other = np.array([per_image[cond][42][n]["dice"] for n in names])
        ax.scatter(base, other, s=16, alpha=0.7, color="#6B8E7B" if cond != "real_repeat2" else "#A8A29A",
                   edgecolor="none")
        ax.plot([0, 1], [0, 1], ls="--", color="#888888", lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("真实基线 Dice")
        ax.set_ylabel(f"{title.split(' vs ')[1]} Dice")
        ax.set_title(f"{title}（seed 42）", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "micro_per_image_delta.png", dpi=200)
    plt.close(fig)

    # 8) 图：验证集训练曲线
    fig, ax = plt.subplots(figsize=(8, 4))
    for cond, label, _, color in CONDS:
        curves = [load_curve(cond, s) for s in SEEDS]
        curves = [c for c in curves if c]
        if not curves:
            continue
        n = min(len(c) for c in curves)
        arr = np.array([[float(c[i]["val_dice"]) for i in range(n)] for c in curves])
        ep = np.arange(1, n + 1)
        ax.plot(ep, arr.mean(0), color=color, lw=1.8, label=label)
        ax.fill_between(ep, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color=color, alpha=0.15)
    ax.set_xlabel("epoch")
    ax.set_ylabel("验证集 Dice")
    ax.set_title("微实验下游 U-Net 验证曲线（3 seeds 均值±标准差）", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "micro_training_curves.png", dpi=200)
    plt.close(fig)

    print(f"\n已保存: {MET/'micro_comparison.json'}")
    print(f"已保存: {MET/'micro_comparison_table.md'}")
    print(f"图: {FIG}")


if __name__ == "__main__":
    main()
