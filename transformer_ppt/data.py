# -*- coding: utf-8 -*-
"""Load experiment results for the PPT. Missing files render as placeholders."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRIC_DIR = ROOT / "outputs" / "metrics"


def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


COMP = load_json(METRIC_DIR / "transformer_comparison.json", [])
ANA = load_json(METRIC_DIR / "transformer_analysis.json", {"summaries": {}, "cost": {}})
MICRO = load_json(ROOT / "outputs" / "micro" / "metrics" / "micro_comparison.json", None)
MICRO_AUD = load_json(ROOT / "outputs" / "micro" / "metrics" / "vae_audit.json", None)


def micro_mean(key, metric="dice"):
    try:
        return MICRO["conditions"][key][metric]["mean"]
    except Exception:
        return None


def micro_std(key, metric="dice"):
    try:
        return MICRO["conditions"][key][metric]["std"]
    except Exception:
        return None


def micro_delta_repeat(key):
    try:
        return MICRO["paired_delta_dice"][key]["vs_repeat2"]["pooled_mean_delta"]
    except Exception:
        return None


def micro_p_repeat(key):
    try:
        return MICRO["paired_delta_dice"][key]["vs_repeat2"]["wilcoxon_p"]
    except Exception:
        return None



def get(ds, name):
    for r in COMP:
        if r.get("dataset") == ds and r.get("name") == name:
            return r
    return None


def f2(v):
    return "—" if v is None else f"{v:.4f}"


def fm(v):
    return "—" if v is None else f"{v:.2f}"


def f3(v):
    return "—" if v is None else f"{v:.3f}"


def f1(v):
    return "—" if v is None else f"{v:.1f}"


def fp(v):
    return "—" if v is None else f"{v:+.4f}"


UNET_BUSI = get("BUSI", "U-Net")
ATT_BUSI = get("BUSI", "Attention U-Net")
TUNET_BUSI = get("BUSI", "T-UNet")
UNET_TN3K = get("TN3K", "U-Net")
ATT_TN3K = get("TN3K", "Attention U-Net")
TUNET_TN3K = get("TN3K", "T-UNet")
CAP_TN3K = get("TN3K", "卷积容量对照")
ONE_L = get("TN3K", "T-UNet 1 层")
FOUR_L = get("TN3K", "T-UNet 4 层")
NO_POS = get("TN3K", "T-UNet 无位置编码")

DELTA_BUSI = (TUNET_BUSI["dice"] - UNET_BUSI["dice"]) if (TUNET_BUSI and UNET_BUSI) else None
DELTA_TN3K = (TUNET_TN3K["dice"] - UNET_TN3K["dice"]) if (TUNET_TN3K and UNET_TN3K) else None
DELTA_ATT_BUSI = (TUNET_BUSI["dice"] - ATT_BUSI["dice"]) if (TUNET_BUSI and ATT_BUSI) else None
DELTA_ATT_TN3K = (TUNET_TN3K["dice"] - ATT_TN3K["dice"]) if (TUNET_TN3K and ATT_TN3K) else None
CAP_DIFF = (TUNET_TN3K["dice"] - CAP_TN3K["dice"]) if (TUNET_TN3K and CAP_TN3K) else None

S_BUSI = ANA.get("summaries", {}).get("busi", {})
S_TN3K = ANA.get("summaries", {}).get("tn3k", {})
COST = ANA.get("cost", {})

H1 = "—"
if DELTA_BUSI is not None and DELTA_TN3K is not None:
    H1 = "支持" if (DELTA_TN3K > DELTA_BUSI and DELTA_TN3K > 0) else ("部分支持" if DELTA_TN3K > 0 else "未获支持")
H2 = "—"
if CAP_DIFF is not None:
    H2 = "支持" if CAP_DIFF > 0.002 else ("证据不足" if CAP_DIFF > -0.002 else "未获支持")
H3 = "—"
if S_TN3K:
    rho = S_TN3K.get("spearman_token_rho", 0)
    p = S_TN3K.get("spearman_token_p", 1)
    H3 = "支持" if (rho > 0.1 and p < 0.05) else ("方向一致但证据不足" if rho > 0 else "未获支持")

ONE_LINE = "待实验结果填入"
if DELTA_BUSI is not None and DELTA_TN3K is not None:
    ONE_LINE = (f"T-UNet vs U-Net：BUSI ΔDice={DELTA_BUSI:+.4f}，"
                f"TN3K ΔDice={DELTA_TN3K:+.4f}；参数仅 +5%。")

D = {
    "unet_busi": UNET_BUSI, "att_busi": ATT_BUSI, "tunet_busi": TUNET_BUSI,
    "unet_tn3k": UNET_TN3K, "att_tn3k": ATT_TN3K, "tunet_tn3k": TUNET_TN3K,
    "cap_tn3k": CAP_TN3K, "one_l": ONE_L, "four_l": FOUR_L, "no_pos": NO_POS,
    "delta_busi": DELTA_BUSI, "delta_tn3k": DELTA_TN3K,
    "delta_att_busi": DELTA_ATT_BUSI, "delta_att_tn3k": DELTA_ATT_TN3K,
    "cap_diff": CAP_DIFF,
    "s_busi": S_BUSI, "s_tn3k": S_TN3K, "cost": COST,
    "h1": H1, "h2": H2, "h3": H3, "one_line": ONE_LINE,
}

# lowercase aliases used by page modules
delta_busi = DELTA_BUSI
delta_tn3k = DELTA_TN3K
delta_att_busi = DELTA_ATT_BUSI
delta_att_tn3k = DELTA_ATT_TN3K
cap_diff = CAP_DIFF
s_busi = S_BUSI
s_tn3k = S_TN3K
cost = COST
h1 = H1
h2 = H2
h3 = H3
one_line = ONE_LINE

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in D.items() if not isinstance(v, dict)}, ensure_ascii=False, indent=2))
