"""Transformer 瓶颈的深入分析：配对统计、分组、注意力图与成本测量。

用法（需先完成训练与 evaluate）:
    python src/analyze_transformer.py

输入:
    outputs/metrics/{unet,tunet,tunet1l,...}_{split}_per_image.csv
    outputs/metrics/{tag}_{split}_summary.json
    outputs/logs/{tag}.csv
    outputs/checkpoints/{tag}_best.pth
    data/splits/{busi,tn3k}_test.txt
输出:
    outputs/metrics/transformer_analysis.json
    outputs/figures/transformer_delta_vs_area_{busi,tn3k}.png
    outputs/figures/transformer_grouped_delta.png
    outputs/figures/transformer_attention_{busi,tn3k}.png
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.stats import spearmanr, wilcoxon

from dataset import IMAGENET_MEAN, IMAGENET_STD, UltrasoundSegDataset
from models import build_model_from_args

C_BLUE = "#8FA3B8"
C_GREEN = "#9DB5A4"
C_MAUVE = "#B7A3B6"
C_ORANGE = "#D8A48F"
C_GRAY = "#9A9A9A"
C_TEXT = "#333333"
ATTN_CMAP = LinearSegmentedColormap.from_list(
    "morandi_attn", ["#31424F", "#6E8CA0", "#B7A3B6", "#D8A48F", "#F5EDE4"]
)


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


setup_cjk_font()


def load_per_image(tag: str, split: str = "test") -> dict:
    path = Path("outputs/metrics") / f"{tag}_{split}_per_image.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["name"]] = {k: float(v) for k, v in row.items() if k != "name"}
    return out


def mask_stats_from_split(split_file: Path, data_root: str, img_size: int = 256) -> dict:
    """逐图计算病灶面积占比、边界复杂度与 16×16 token 占用。"""
    stats = {}
    for line in split_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        img_rel, masks_rel = line.split("\t")
        name = Path(img_rel).stem
        masks = []
        for rel in masks_rel.split(","):
            arr = np.array(Image.open(Path(data_root) / rel).convert("L"))
            if arr.shape != (img_size, img_size):
                arr = np.array(
                    Image.fromarray(arr).resize((img_size, img_size), Image.NEAREST)
                )
            masks.append(arr)
        raw = np.maximum.reduce(masks) if len(masks) > 1 else masks[0]
        mask = (raw > 127).astype(np.uint8)
        area_frac = float(mask.mean())
        boundary = mask.astype(bool) ^ binary_erosion(mask.astype(bool))
        boundary_ratio = float(boundary.sum() / max(int(mask.sum()), 1))
        pooled = F.adaptive_max_pool2d(
            torch.from_numpy(mask)[None, None].float(), (16, 16)
        )[0, 0]
        token_occ = int((pooled > 0).sum().item())
        stats[name] = {
            "area_frac": area_frac,
            "boundary_ratio": boundary_ratio,
            "token_occ": token_occ,
        }
    return stats


def paired_dataframe(ds: str, stats_by_name: dict) -> pd.DataFrame:
    base = load_per_image(f"unet_{ds}")
    new = load_per_image(f"tunet_{ds}")
    names = sorted(set(base) & set(new))
    rows = []
    for name in names:
        b, n = base[name], new[name]
        st = stats_by_name.get(name, {})
        rows.append(
            {
                "name": name,
                "base_dice": b["dice"],
                "new_dice": n["dice"],
                "base_iou": b["iou"],
                "new_iou": n["iou"],
                "base_hd95": b["hd95"],
                "new_hd95": n["hd95"],
                "delta_dice": n["dice"] - b["dice"],
                "delta_hd95": n["hd95"] - b["hd95"],
                "area_frac": st.get("area_frac", np.nan),
                "boundary_ratio": st.get("boundary_ratio", np.nan),
                "token_occ": st.get("token_occ", np.nan),
            }
        )
    return pd.DataFrame(rows)


def safe_wilcoxon(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 10 or np.allclose(values, 0):
        return None, None
    try:
        stat, p = wilcoxon(values, zero_method="wilcox")
        return float(stat), float(p)
    except ValueError:
        return None, None


def summarize_groups(df: pd.DataFrame) -> list:
    bins = [0.0, 0.01, 0.10, 1.01]
    labels = ["小 (<1%)", "中 (1-10%)", "大 (≥10%)"]
    df = df.copy()
    df["size_group"] = pd.cut(df["area_frac"], bins=bins, labels=labels, right=False)
    out = []
    for label in labels:
        g = df[df["size_group"] == label]
        out.append(
            {
                "group": label,
                "n": int(len(g)),
                "mean_delta": float(g["delta_dice"].mean()) if len(g) else None,
                "std_delta": float(g["delta_dice"].std(ddof=1)) if len(g) > 1 else None,
                "median_delta": float(g["delta_dice"].median()) if len(g) else None,
                "improved": int((g["delta_dice"] > 0.02).sum()) if len(g) else 0,
                "degraded": int((g["delta_dice"] < -0.02).sum()) if len(g) else 0,
            }
        )
    return out


def paired_summary(ds: str, df: pd.DataFrame) -> dict:
    delta = df["delta_dice"].to_numpy()
    delta_hd = df["delta_hd95"].to_numpy()
    stat, p = safe_wilcoxon(delta)
    stat_hd, p_hd = safe_wilcoxon(delta_hd)
    rho_area, p_area = spearmanr(df["area_frac"], delta, nan_policy="omit")
    rho_tok, p_tok = spearmanr(df["token_occ"], delta, nan_policy="omit")
    top_improved = (
        df.sort_values("delta_dice", ascending=False)
        .head(5)[["name", "delta_dice", "base_dice", "new_dice", "area_frac", "token_occ"]]
        .to_dict(orient="records")
    )
    top_degraded = (
        df.sort_values("delta_dice", ascending=True)
        .head(5)[["name", "delta_dice", "base_dice", "new_dice", "area_frac", "token_occ"]]
        .to_dict(orient="records")
    )
    return {
        "dataset": ds,
        "n": int(len(df)),
        "mean_delta_dice": float(np.mean(delta)),
        "median_delta_dice": float(np.median(delta)),
        "std_delta_dice": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
        "mean_delta_hd95": float(np.mean(delta_hd)),
        "median_delta_hd95": float(np.median(delta_hd)),
        "wilcoxon_dice_stat": stat,
        "wilcoxon_dice_p": p,
        "wilcoxon_hd95_stat": stat_hd,
        "wilcoxon_hd95_p": p_hd,
        "improved_002": int((delta > 0.02).sum()),
        "degraded_002": int((delta < -0.02).sum()),
        "stable_002": int((np.abs(delta) <= 0.02).sum()),
        "improved_005": int((delta > 0.05).sum()),
        "degraded_005": int((delta < -0.05).sum()),
        "spearman_area_rho": float(rho_area),
        "spearman_area_p": float(p_area),
        "spearman_token_rho": float(rho_tok),
        "spearman_token_p": float(p_tok),
        "groups": summarize_groups(df),
        "top_improved": top_improved,
        "top_degraded": top_degraded,
    }


def color_by_delta(delta: np.ndarray):
    colors = np.full(len(delta), C_GRAY, dtype=object)
    colors[delta > 0.02] = C_BLUE
    colors[delta < -0.02] = C_ORANGE
    return colors


def draw_delta_scatter(ds: str, df: pd.DataFrame, summary: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    delta = df["delta_dice"].to_numpy()
    colors = color_by_delta(delta)

    ax = axes[0]
    area_mask = df["area_frac"].to_numpy() > 0
    area_vals = df["area_frac"].to_numpy()[area_mask]
    area_delta = delta[area_mask]
    ax.scatter(area_vals, area_delta, c=color_by_delta(area_delta), s=20, alpha=0.8,
               edgecolors="white", linewidths=0.4)
    ax.axhline(0.0, color="#777777", linewidth=0.9, linestyle="--")
    for x in (0.01, 0.10):
        ax.axvline(x, color="#BBBBBB", linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel("病灶面积占比（对数坐标）", fontsize=10)
    ax.set_ylabel("ΔDice（T-UNet − U-Net）", fontsize=10)
    ax.set_title(
        f"{ds.upper()}：ΔDice vs 病灶面积\n"
        f"Spearman ρ={summary['spearman_area_rho']:.2f}, p={summary['spearman_area_p']:.3g}",
        fontsize=10.5,
    )
    ax.grid(color="#E5E7E9", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1]
    ax.scatter(df["token_occ"], delta, c=colors, s=20, alpha=0.8, edgecolors="white", linewidths=0.4)
    ax.axhline(0.0, color="#777777", linewidth=0.9, linestyle="--")
    ax.set_xlabel("16×16 网格中覆盖病灶的 token 数", fontsize=10)
    ax.set_ylabel("ΔDice（T-UNet − U-Net）", fontsize=10)
    ax.set_title(
        f"{ds.upper()}：ΔDice vs token 占用\n"
        f"Spearman ρ={summary['spearman_token_rho']:.2f}, p={summary['spearman_token_p']:.3g}",
        fontsize=10.5,
    )
    ax.grid(color="#E5E7E9", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=C_BLUE, label="提升 (>0.02)", markersize=6),
        Line2D([0], [0], marker="o", linestyle="", color=C_ORANGE, label="退化 (<-0.02)", markersize=6),
        Line2D([0], [0], marker="o", linestyle="", color=C_GRAY, label="稳定", markersize=6),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    path = out_dir / f"transformer_delta_vs_area_{ds}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def draw_grouped_delta(all_summaries: dict, out_dir: Path):
    groups = ["小 (<1%)", "中 (1-10%)", "大 (≥10%)"]
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = np.arange(len(groups))
    width = 0.36
    for i, (ds, color) in enumerate([("busi", C_BLUE), ("tn3k", C_MAUVE)]):
        if ds not in all_summaries:
            continue
        stats = {g["group"]: g for g in all_summaries[ds]["groups"]}
        vals, errs, ns = [], [], []
        for g in groups:
            s = stats[g]
            vals.append(s["mean_delta"] if s["mean_delta"] is not None else 0.0)
            if s["std_delta"] is not None and s["n"] > 1:
                errs.append(s["std_delta"] / math.sqrt(s["n"]))
            else:
                errs.append(0.0)
            ns.append(s["n"])
        bars = ax.bar(
            x + (i - 0.5) * width, vals, width, yerr=errs, color=color,
            edgecolor="white", linewidth=0.8, capsize=3, label=ds.upper(),
            error_kw={"elinewidth": 0.9, "ecolor": "#777777"},
        )
        for b, v, n in zip(bars, vals, ns):
            ax.text(
                b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.012),
                f"n={n}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=7.2, color=C_TEXT,
            )
    ax.axhline(0.0, color="#777777", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylabel("平均 ΔDice（T-UNet − U-Net）", fontsize=10)
    ax.set_title("按病灶面积分组的平均 ΔDice（误差棒：SEM）", fontsize=11)
    ax.grid(axis="y", color="#E5E7E9", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = out_dir / "transformer_grouped_delta.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def load_model(tag: str, device):
    ckpt_path = Path("outputs/checkpoints") / f"{tag}_best.pth"
    if not ckpt_path.exists():
        return None, None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model_from_args(ckpt["args"])
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict(model, image_t, device):
    logits = model(image_t.unsqueeze(0).to(device))
    return (torch.sigmoid(logits)[0, 0] > 0.5).float().cpu().numpy()


@torch.no_grad()
def attention_map(model, image_t, device):
    model.bottleneck.capture_attn = True
    model(image_t.unsqueeze(0).to(device))
    model.bottleneck.capture_attn = False
    if not model.bottleneck.last_attn:
        return np.zeros((256, 256), dtype=np.float32)
    attn = torch.stack(model.bottleneck.last_attn).mean(dim=0)  # (1, N, N)
    attn = attn.mean(dim=1)[0]  # (N,)
    n = attn.numel()
    h = w = int(round(math.sqrt(n)))
    attn = attn.reshape(h, w)
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    attn = F.interpolate(
        attn[None, None], size=(256, 256), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    return attn


def select_cases(df: pd.DataFrame) -> dict:
    df = df.sort_values("delta_dice").reset_index(drop=True)
    median_delta = df["delta_dice"].median()
    median_idx = int((df["delta_dice"] - median_delta).abs().argsort().iloc[0])
    return {
        "退化最多": df.iloc[0]["name"],
        "接近中位": df.iloc[median_idx]["name"],
        "提升最多": df.iloc[-1]["name"],
    }


def make_attention_figure(ds: str, cases: dict, out_dir: Path, data_root: str, img_size: int, device):
    split_file = Path(data_root) / "splits" / f"{ds}_test.txt"
    ds_obj = UltrasoundSegDataset(split_file, data_root, img_size, train=False)
    name_to_idx = {Path(item[0]).stem: i for i, item in enumerate(ds_obj.items)}
    base_model, _ = load_model(f"unet_{ds}", device)
    tunet_model, _ = load_model(f"tunet_{ds}", device)
    if base_model is None or tunet_model is None:
        print(f"skip attention {ds}: checkpoint missing")
        return

    case_rows = []
    for case_type, name in cases.items():
        if name not in name_to_idx:
            continue
        sample = ds_obj[name_to_idx[name]]
        image_t = sample["image"]
        gt = sample["mask"][0].numpy().astype(np.uint8)
        base_pred = predict(base_model, image_t, device)
        new_pred = predict(tunet_model, image_t, device)
        attn = attention_map(tunet_model, image_t, device)
        disp = sample["image"].permute(1, 2, 0).numpy() * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
        disp = np.clip(disp, 0, 1)
        dice_base = 2 * (base_pred * gt).sum() / max(base_pred.sum() + gt.sum(), 1)
        dice_new = 2 * (new_pred * gt).sum() / max(new_pred.sum() + gt.sum(), 1)
        case_rows.append(
            {
                "case_type": case_type,
                "name": name,
                "disp": disp,
                "gt": gt,
                "base_pred": base_pred,
                "new_pred": new_pred,
                "attn": attn,
                "delta": float(dice_new - dice_base),
            }
        )

    if not case_rows:
        return
    n = len(case_rows)
    fig, axes = plt.subplots(n, 5, figsize=(16, 3.1 * n))
    if n == 1:
        axes = np.array([axes])
    titles = ["原图", "真值 GT", "U-Net", "T-UNet", "瓶颈注意力"]
    for row, item in enumerate(case_rows):
        ax = axes[row, 0]
        ax.imshow(item["disp"])
        ax.set_ylabel(
            f"{item['case_type']}\n{item['name']}\nΔDice={item['delta']:+.3f}",
            fontsize=8.5,
        )
        ax = axes[row, 1]
        ax.imshow(item["gt"], cmap="gray", vmin=0, vmax=1)
        ax = axes[row, 2]
        ax.imshow(item["base_pred"], cmap="gray", vmin=0, vmax=1)
        ax = axes[row, 3]
        ax.imshow(item["new_pred"], cmap="gray", vmin=0, vmax=1)
        ax = axes[row, 4]
        ax.imshow(item["disp"])
        ax.imshow(item["attn"], cmap=ATTN_CMAP, alpha=0.55, vmin=0, vmax=1)
        for col in range(5):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=10.5)
    fig.suptitle(
        f"{ds.upper()} 测试集典型案例：U-Net vs T-UNet 与瓶颈平均注意力",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    path = out_dir / f"transformer_attention_{ds}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def train_stats(tag: str):
    path = Path("outputs/logs") / f"{tag}.csv"
    if not path.exists():
        return None, None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None
    return len(rows), sum(float(r["sec"]) for r in rows) / 60.0


@torch.no_grad()
def measure_inference(tag: str, device, warmup: int = 10, runs: int = 50):
    if device.type != "cuda":
        return None
    model, ckpt = load_model(tag, device)
    if model is None:
        return None
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(1, 3, 256, 256, device=device)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(runs):
        model(x)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / runs
    epochs, minutes = train_stats(tag)
    return {
        "params_m": n_params,
        "inference_ms_per_image": float(ms),
        "epochs": epochs,
        "train_min": minutes,
    }


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return None if math.isnan(value) else value
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["busi", "tn3k"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--skip-cost", action="store_true", help="跳过推理成本测量（调试/CPU 预览用）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / "figures"
    metrics_dir = Path(args.out_dir) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_summaries = {}
    for ds in args.datasets:
        split_file = Path(args.data_root) / "splits" / f"{ds}_test.txt"
        stats = mask_stats_from_split(split_file, args.data_root, args.img_size)
        df = paired_dataframe(ds, stats)
        summary = paired_summary(ds, df)
        all_summaries[ds] = summary
        print(
            f"{ds}: n={summary['n']} meanΔDice={summary['mean_delta_dice']:+.4f} "
            f"median={summary['median_delta_dice']:+.4f} p={summary['wilcoxon_dice_p']}"
        )
        draw_delta_scatter(ds, df, summary, out_dir)
        cases = select_cases(df)
        make_attention_figure(ds, cases, out_dir, args.data_root, args.img_size, device)

    draw_grouped_delta(all_summaries, out_dir)

    cost_tags = [
        "unet_busi", "attunet_busi", "tunet_busi",
        "unet_tn3k", "attunet_tn3k", "tunet_tn3k",
        "tunet1l_tn3k", "tunet4l_tn3k", "tunetnopos_tn3k", "convcap_tn3k",
    ]
    cost = {}
    if not args.skip_cost:
        cost = {tag: measure_inference(tag, device) for tag in cost_tags}

    result = {"summaries": all_summaries, "cost": {k: v for k, v in cost.items() if v is not None}}
    path = metrics_dir / "transformer_analysis.json"
    path.write_text(
        json.dumps(to_jsonable(result), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("saved", path)


if __name__ == "__main__":
    main()
