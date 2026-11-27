# -*- coding: utf-8 -*-
"""Pages 05-08: setup, main results, ablation, paired analysis."""
from common import (
    INK, NAVY, BLUE, STEEL, GREEN, MAUVE, ORANGE, PALE, PALE2,
    WHITE, GREY, LGREY, RED, SAGE, BG,
    T, N, R, L, C, PATH, bg, panel, card, header, takeaway, chip, badge,
    bullet, arrow_h, arrow_v, hairline, table, svg,
)
import data as D


def _r(r, key, default=0.0):
    return r[key] if r else default


def s05_setup():
    out = [bg()]
    out.append(header("04 / 我们怎么跑", "我们实际跑了什么：6 组新实验，同一套协议", 5,
                      "复用 4 组基线；新模型从头训练；固定 seed；权重/日志/指标齐全"))
    out.append(T(1216, 121, "对应评价：完整 + 可复现（30%）", 9, GREY, anchor="end"))
    cards = [
        ("我们用的数据", ["BUSI：517 / 64 / 66", "TN3K：2303 / 576 / 614", "256×256；ImageNet 归一化", "seed = 42"], STEEL),
        ("我们怎么训练", ["BCEWithLogits + Soft Dice", "Adam 1e-3，余弦退火", "150 epochs；早停 30", "batch 16；AMP；RTX 3070"], GREEN),
        ("我们怎么评价", ["Dice / IoU / HD95", "SE / SP / ACC", "参数量 / 训练 / 推理", "配对 Wilcoxon；面积分组"], MAUVE),
    ]
    x = 64
    for title, items, color in cards:
        out.append(card(x, 215, 360, 190, "white", 14))
        out.append(R(x, 215, 360, 5, color, 1, None, 0, 2))
        out.append(T(x + 24, 252, title, 16, INK, 700))
        yy = 286
        for item in items:
            out.append(R(x + 24, yy - 7, 5, 5, color, 1, None, 0, 1))
            out.append(T(x + 40, yy, item, 11, GREY))
            yy += 25
        x += 396

    out.append(T(64, 442, "实验矩阵：2 组主实验 + 4 组 TN3K 消融", 14, NAVY, 700))
    rows = [
        ["tunet_busi", "BUSI", "T-UNet", "小数据条件"],
        ["tunet_tn3k", "TN3K", "T-UNet", "较大数据条件"],
        ["tunet1l_tn3k", "TN3K", "T-UNet 1 层", "深度消融"],
        ["tunet4l_tn3k", "TN3K", "T-UNet 4 层", "深度消融"],
        ["tunetnopos_tn3k", "TN3K", "无位置编码", "位置编码消融"],
        ["convcap_tn3k", "TN3K", "卷积容量对照", "排除参数解释"],
    ]
    out.append(table(64, 462, 1152, [220, 110, 260, 260],
                     ["标签", "数据集", "模型", "目的"], rows,
                     row_h=24, font_size=10.5, header_size=10.5,
                     highlight_rows={0, 1}))
    out.append(takeaway("6 组全部完成训练 + 测试评估；一条命令重跑：bash run_transformer.sh。", y=645, accent=STEEL))
    return svg("\n".join(out))


def s06_main():
    out = [bg()]
    out.append(header("05 / 主结果", "我们看到的第一个事实：收益是条件的", 6,
                      "TN3K 稳定小涨；BUSI 均值涨、中位几乎不动；均值与逐图方差一起看"))
    # left table
    out.append(card(64, 212, 700, 372, "white", 14))
    out.append(T(88, 248, "我们跑出的主结果（测试集）", 14, NAVY, 700))
    rows = []
    for ds, u, a, t in [
        ("BUSI", D.UNET_BUSI, D.ATT_BUSI, D.TUNET_BUSI),
        ("TN3K", D.UNET_TN3K, D.ATT_TN3K, D.TUNET_TN3K),
    ]:
        base = _r(u, "dice", None)
        for name, r in [("U-Net", u), ("Attention U-Net", a), ("T-UNet", t)]:
            delta = (r["dice"] - base) if (r and base is not None) else None
            rows.append([
                ds, name,
                D.f2(r["dice"]) if r else "—",
                D.fm(r["hd95"]) if r else "—",
                "—" if name == "U-Net" or delta is None else f"{delta:+.4f}",
            ])
    out.append(table(88, 270, 652, [80, 220, 120, 120, 112],
                     ["数据集", "模型", "Dice", "HD95", "ΔDice"], rows,
                     row_h=30, font_size=11, header_size=10.5,
                     highlight_rows={2, 5}))
    out.append(T(88, 530, "绝对提升不大时，逐图分布与 HD95 的偏态比均值更重要。", 10.5, GREY))

    # right bar chart
    out.append(card(790, 212, 426, 372, "white", 14))
    out.append(T(814, 248, "Dice 对比（测试集）", 14, NAVY, 700))
    # chart geometry
    x0, y0, cw, ch = 830, 290, 350, 210
    base_y = y0 + ch
    max_v = 0.90
    out.append(L(x0, base_y, x0 + cw, base_y, LGREY, 1))
    for g in (0.2, 0.4, 0.6, 0.8):
        yy = base_y - ch * g / max_v
        out.append(L(x0, yy, x0 + cw, yy, "#E6EAEC", 1, 0.8))
        out.append(T(x0 - 8, yy + 3, f"{g:.1f}", 8.5, GREY, anchor="end"))
    groups = [
        ("BUSI", [D.UNET_BUSI, D.ATT_BUSI, D.TUNET_BUSI]),
        ("TN3K", [D.UNET_TN3K, D.ATT_TN3K, D.TUNET_TN3K]),
    ]
    colors = [STEEL, GREEN, MAUVE]
    gx = x0 + 40
    for glabel, vals in groups:
        for i, (r, color) in enumerate(zip(vals, colors)):
            v = _r(r, "dice", 0.0) or 0.0
            h = ch * v / max_v
            xx = gx + i * 42
            out.append(R(xx, base_y - h, 34, h, color, 0.92, None, 0, 3))
            if r:
                out.append(T(xx + 17, base_y - h - 7, f"{v:.3f}", 8, INK, 700, anchor="middle"))
        out.append(T(gx + 58, base_y + 22, glabel, 10.5, INK, 700, anchor="middle"))
        gx += 170
    # legend
    for i, (label, color) in enumerate([("U-Net", STEEL), ("AttU-Net", GREEN), ("T-UNet", MAUVE)]):
        out.append(R(830 + i * 110, 540, 9, 9, color, 1, None, 0, 2))
        out.append(T(845 + i * 110, 549, label, 9.5, GREY))
    out.append(takeaway(D.ONE_LINE + f"  H1：{D.h1}", y=610, accent=MAUVE))
    return svg("\n".join(out))


def s07_ablation():
    out = [bg()]
    out.append(header("06 / 深入分析①", "我们做了参数匹配对照：是注意力，还是参数？", 7,
                      "TN3K；同协议；卷积容量对照是关键证据"))
    out.append(T(1216, 121, "对应评价：深入分析（30%）", 9, GREY, anchor="end"))
    out.append(card(64, 212, 700, 372, "white", 14))
    out.append(T(88, 248, "TN3K 消融结果", 14, NAVY, 700))
    rows = []
    for name in ["U-Net", "T-UNet", "T-UNet 1 层", "T-UNet 4 层", "T-UNet 无位置编码", "卷积容量对照"]:
        r = {"U-Net": D.UNET_TN3K, "T-UNet": D.TUNET_TN3K, "T-UNet 1 层": D.ONE_L,
             "T-UNet 4 层": D.FOUR_L, "T-UNet 无位置编码": D.NO_POS,
             "卷积容量对照": D.CAP_TN3K}.get(name)
        rows.append([
            name,
            D.f2(r["dice"]) if r else "—",
            D.fm(r["hd95"]) if r else "—",
            D.fm(r["params_m"]) if r else "—",
            D.f1(r["train_min"]) if r and r.get("train_min") is not None else "—",
        ])
    out.append(table(88, 270, 652, [230, 110, 110, 110, 92],
                     ["模型", "Dice", "HD95", "参数量(M)", "训练(min)"], rows,
                     row_h=30, font_size=10.5, header_size=10,
                     highlight_rows={1, 5}))
    out.append(hairline(88, 740, 484, LGREY))
    cap_d = _r(D.CAP_TN3K, "dice", 0.0)
    tun_d = _r(D.TUNET_TN3K, "dice", 0.0)
    one_d = _r(D.ONE_L, "dice", 0.0)
    four_d = _r(D.FOUR_L, "dice", 0.0)
    nopos_d = _r(D.NO_POS, "dice", 0.0)
    cap_diff_txt = "—" if D.CAP_DIFF is None else f"{D.CAP_DIFF:+.4f}"
    out.append(T(88, 490, "假设：若只是参数变多，参数匹配卷积对照应追平 T-UNet。", 10.0, GREY))
    out.append(T(88, 512, f"证据：卷积对照 {cap_d:.4f} vs T-UNet {tun_d:.4f}（Δ {cap_diff_txt}）；", 10.0, INK))
    out.append(T(88, 534, f"4 层 {four_d:.4f}；1 层 {one_d:.4f}；无位置编码 {nopos_d:.4f}。", 10.0, INK))
    out.append(T(88, 558, "结论：不是越深越好；注意力有独立贡献，但幅度有限。", 10.2, MAUVE, 700))

    # right horizontal bars
    out.append(card(790, 212, 426, 372, "white", 14))
    out.append(T(814, 248, "Dice（TN3K）", 14, NAVY, 700))
    variants = [
        ("U-Net", D.UNET_TN3K, STEEL),
        ("T-UNet", D.TUNET_TN3K, MAUVE),
        ("1 层", D.ONE_L, "#CBBCC9"),
        ("4 层", D.FOUR_L, "#A98FA7"),
        ("无位置编码", D.NO_POS, "#D3C5D2"),
        ("卷积对照", D.CAP_TN3K, ORANGE),
    ]
    xb, yb = 830, 288
    bar_max_w = 250
    for i, (label, r, color) in enumerate(variants):
        v = _r(r, "dice", 0.0) or 0.0
        w = max(2, int(bar_max_w * (v - 0.70) / 0.15)) if v else 2
        yy = yb + i * 42
        out.append(T(xb - 8, yy + 12, label, 9.5, GREY, anchor="end"))
        out.append(R(xb, yy, w, 16, color, 0.95, None, 0, 4))
        out.append(T(xb + w + 7, yy + 12, f"{v:.3f}" if r else "—", 9, INK, 700))
    out.append(L(xb, yb + 6 * 42 + 2, xb + bar_max_w, yb + 6 * 42 + 2, LGREY, 1))
    out.append(T(xb, yb + 6 * 42 + 20, "Dice 轴从 0.70 起，仅用于比较差异", 8.5, GREY))
    cap_diff = "—" if D.CAP_DIFF is None else f"{D.CAP_DIFF:+.4f}"
    out.append(takeaway(f"所以“只是参数变多”解释不了一切；深度也不是越深越好（H2：{D.h2}）。", y=610, accent=ORANGE))
    return svg("\n".join(out))


def _stat_card(x, y, w, h, title, main, sub, color):
    out = [card(x, y, w, h, "white", 14)]
    out.append(R(x, y, 5, h, color, 1, None, 0, 2))
    out.append(T(x + 22, y + 30, title, 12, GREY, 700))
    out.append(T(x + 22, y + 78, main, 30, color, 700, family="Arial"))
    out.append(T(x + 22, y + 106, sub, 10.5, GREY))
    return "\n".join(out)


def s08_paired():
    out = [bg()]
    out.append(header("07 / 深入分析②", "我们逐图核对：平均提升是不是少数图像撑起来的？", 8,
                      "逐图配对；阈值 |ΔDice| > 0.02"))
    s_busi = D.S_BUSI or {}
    s_tn3k = D.S_TN3K or {}
    cards = [
        ("BUSI", f"{s_busi.get('mean_delta_dice', 0):+.4f}",
         f"中位 {s_busi.get('median_delta_dice', 0):+.4f}｜p={s_busi.get('wilcoxon_dice_p', 1):.3g}", STEEL),
        ("TN3K", f"{s_tn3k.get('mean_delta_dice', 0):+.4f}",
         f"中位 {s_tn3k.get('median_delta_dice', 0):+.4f}｜p={s_tn3k.get('wilcoxon_dice_p', 1):.3g}", MAUVE),
    ]
    x = 64
    for title, main, sub, color in cards:
        out.append(_stat_card(x, 215, 360, 125, f"{title} 平均 ΔDice", main, sub, color))
        x += 396
    out.append(_stat_card(856, 215, 360, 125, "测试集样本量",
                          f"{s_busi.get('n', 66)} / {s_tn3k.get('n', 614)}",
                          "BUSI / TN3K 测试图像", GREY))

    # stacked bars
    out.append(card(64, 365, 700, 220, "white", 14))
    out.append(T(88, 400, "BUSI / TN3K：提升、稳定、退化", 13, NAVY, 700))
    groups = [("BUSI", s_busi, STEEL), ("TN3K", s_tn3k, MAUVE)]
    y = 440
    for label, s, color in groups:
        total = max(1, s.get("n", 1))
        imp = s.get("improved_002", 0)
        deg = s.get("degraded_002", 0)
        sta = s.get("stable_002", total - imp - deg)
        x0, wmax = 150, 520
        w1 = wmax * imp / total
        w2 = wmax * sta / total
        w3 = wmax * deg / total
        out.append(T(88, y + 17, label, 11, INK, 700))
        out.append(R(x0, y, w1, 22, color, 0.95, None, 0, 3))
        out.append(R(x0 + w1, y, w2, 22, PALE2, 1, None, 0, 0))
        out.append(R(x0 + w1 + w2, y, w3, 22, ORANGE, 0.95, None, 0, 3))
        out.append(T(x0 + w1 / 2, y + 15, str(imp), 9.5, WHITE, 700, anchor="middle"))
        out.append(T(x0 + w1 + w2 / 2, y + 15, str(sta), 9.5, GREY, 700, anchor="middle"))
        out.append(T(x0 + w1 + w2 + w3 / 2, y + 15, str(deg), 9.5, WHITE, 700, anchor="middle"))
        out.append(T(x0 + wmax + 16, y + 15, f"n={total}", 9.5, GREY))
        y += 58
    out.append(T(88, 552, "提升：Δ>+0.02；退化：Δ<−0.02；其余为稳定。", 9.2, GREY))
    b_imp, b_deg = s_busi.get("improved_002", 0), s_busi.get("degraded_002", 0)
    t_imp, t_deg = s_tn3k.get("improved_002", 0), s_tn3k.get("degraded_002", 0)
    out.append(T(88, 575, f"结论：BUSI {b_imp} 涨 {b_deg} 跌，均值不可靠；"
                          f"TN3K {t_imp} 涨 {t_deg} 跌，方向更稳。", 9.2, MAUVE, 700))

    # cases table
    out.append(card(790, 365, 426, 220, "white", 14))
    out.append(T(814, 400, "两端案例", 13, NAVY, 700))
    rows = []
    for ds, s in [("BUSI", s_busi), ("TN3K", s_tn3k)]:
        for key, label in [("top_improved", "最好"), ("top_degraded", "最差")]:
            items = s.get(key, [])
            if items:
                it = items[0]
                rows.append([ds, label, it.get("name", "—"), f"{it.get('delta_dice', 0):+.3f}"])
    if not rows:
        rows = [["—", "—", "待结果填入", "—"]]
    out.append(table(814, 420, 378, [70, 70, 170, 68],
                     ["数据集", "类型", "图像", "ΔDice"], rows,
                     row_h=26, font_size=9.5, header_size=9.5))
    out.append(takeaway("所以 BUSI 不能只看均值；TN3K 的分布更稳。下一步：解释退化病例。", y=610, accent=ORANGE))
    return svg("\n".join(out))
