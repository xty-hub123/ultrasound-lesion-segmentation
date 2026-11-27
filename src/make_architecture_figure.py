"""绘制 T-UNet 结构图（独立图片）。

修正点：
- 编码器箭头向下（下采样）
- 解码器箭头向上（上采样）
- 跳跃连接箭头向右（编码器 -> 解码器）
- 瓶颈连接方向明确：编码器 -> 瓶颈 -> 解码器

输出:
    docs/Transformer模型结构图.png
    docs/Transformer模型结构图.pdf
    docs/Transformer模型结构图.svg
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

C_ENC = "#7C8B99"
C_DEC = "#7E9A88"
C_BOT = "#9A8A9E"
C_ARROW = "#4F6473"
C_SKIP = "#AEBCC9"
C_TEXT = "#333333"
C_GREY = "#6B6B6B"
C_BG = "#F7F8F9"
C_PANEL = "#FFFFFF"


def setup_cjk_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "WenQuanYi Zen Hei"):
        if cand in names:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False


setup_cjk_font()


def box(ax, x, y, w, h, text, color, fontsize=11):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor=color, edgecolor="none", zorder=2,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color="white", zorder=3, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.8, style="-|>", ms=13, rad=0.0, z=1):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0,
        connectionstyle=f"arc3,rad={rad}", zorder=z,
    ))


def main():
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.add_patch(FancyBboxPatch(
        (0.2, 0.2), 15.6, 8.2, boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=C_PANEL, edgecolor="#E3E7EA", linewidth=1.0, zorder=0,
    ))

    # 标题与说明
    ax.text(0.6, 8.35, "T-UNet：只改 1/16 瓶颈", fontsize=17, fontweight="bold",
            color=C_TEXT, ha="left", va="center")
    ax.text(0.6, 7.98, "编码器 / 解码器 / 跳跃连接与 U-Net 完全一致；唯一变量是瓶颈",
            fontsize=10.5, color=C_GREY, ha="left", va="center")
    ax.text(15.4, 8.10, "新增参数 +1.58M（≈ +5.1%）", fontsize=9.5,
            color=C_BOT, ha="right", va="center")
    ax.text(15.4, 7.80, "参数匹配卷积对照 +1.59M（差 <1%）", fontsize=8.8,
            color=C_GREY, ha="right", va="center")

    # 输入 / 输出
    ax.text(0.45, 6.95, "输入\n256×256×3", fontsize=9.5, color=C_TEXT,
            ha="left", va="center", linespacing=1.2)
    arrow(ax, 0.45, 6.45, 1.00, 6.45, lw=1.6)
    ax.text(14.05, 6.95, "输出\n256×256×1", fontsize=9.5, color=C_TEXT,
            ha="left", va="center", linespacing=1.2)
    arrow(ax, 13.40, 6.45, 13.95, 6.45, lw=1.6)

    # 编码器（左，向下）
    ex, ew, eh = 1.00, 2.20, 1.00
    enc_y = [6.00, 4.55, 3.10, 1.65]
    enc_labels = ["64 · 256²", "128 · 128²", "256 · 64²", "512 · 32²"]
    for y, label in zip(enc_y, enc_labels):
        box(ax, ex, y, ew, eh, label, C_ENC, fontsize=11)
    for y1, y2 in zip(enc_y[:-1], enc_y[1:]):
        arrow(ax, ex + ew / 2, y1, ex + ew / 2, y2 + eh + 0.03, lw=1.7)
    ax.text(ex + ew / 2, 7.28, "编码器（下采样）", fontsize=10, color=C_ENC,
            ha="center", va="center", fontweight="bold")

    # 解码器（右，向上）
    dx, dw, dh = 11.20, 2.20, 1.00
    dec_y = [1.65, 3.10, 4.55, 6.00]
    dec_labels = ["512 · 32²", "256 · 64²", "128 · 128²", "64 · 256²"]
    for y, label in zip(dec_y, dec_labels):
        box(ax, dx, y, dw, dh, label, C_DEC, fontsize=11)
    for y1, y2 in zip(dec_y[:-1], dec_y[1:]):
        # 从下方块的上边 -> 上方块的下边，箭头头部朝上
        arrow(ax, dx + dw / 2, y1 + dh, dx + dw / 2, y2 - 0.03, lw=1.7)
    ax.text(dx + dw / 2, 7.28, "解码器（上采样）", fontsize=10, color=C_DEC,
            ha="center", va="center", fontweight="bold")

    # 跳跃连接（向右）
    for y in enc_y:
        arrow(ax, ex + ew, y + eh / 2, dx - 0.04, y + eh / 2,
              color=C_SKIP, lw=1.2, ms=10, rad=-0.06, z=0)
    ax.text((ex + ew + dx) / 2, 6.92, "跳跃连接（编码器 → 解码器）", fontsize=8.8,
            color="#7A8894", ha="center", va="center")

    # 瓶颈
    bx, by, bw, bh = 6.00, 0.35, 3.80, 1.15
    box(ax, bx, by, bw, bh,
        "Transformer Encoder ×2\n16×16 = 256 tokens\n2D 位置编码 + 4 头自注意力\n残差：x + Transformer(x)",
        C_BOT, fontsize=9.2)
    ax.text(bx - 0.10, by + bh / 2 + 0.18, "1/16 瓶颈", fontsize=9, color="#6F5F6F",
            ha="right", va="center", fontweight="bold")

    # 编码器 -> 瓶颈（向下，再向右）
    mid_y = by + bh / 2
    ax.add_line(Line2D([ex + ew / 2, ex + ew / 2], [1.65, mid_y],
                       color=C_ARROW, lw=1.7, zorder=1))
    arrow(ax, ex + ew / 2, mid_y, bx - 0.04, mid_y, lw=1.7)

    # 瓶颈 -> 解码器（向右，再向上）
    ax.add_line(Line2D([bx + bw, dx + dw / 2], [mid_y, mid_y],
                       color=C_ARROW, lw=1.7, zorder=1))
    arrow(ax, dx + dw / 2, mid_y, dx + dw / 2, 1.65 - 0.03, lw=1.7)

    # 图例
    lx, ly = 0.55, 0.35
    ax.add_patch(FancyBboxPatch((lx, ly), 0.16, 0.16, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=C_ENC, edgecolor="none"))
    ax.text(lx + 0.24, ly + 0.08, "编码器", fontsize=8.5, color=C_GREY, va="center")
    ax.add_patch(FancyBboxPatch((lx + 1.15, ly), 0.16, 0.16, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=C_DEC, edgecolor="none"))
    ax.text(lx + 1.39, ly + 0.08, "解码器", fontsize=8.5, color=C_GREY, va="center")
    ax.add_patch(FancyBboxPatch((lx + 2.30, ly), 0.16, 0.16, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=C_BOT, edgecolor="none"))
    ax.text(lx + 2.54, ly + 0.08, "Transformer 瓶颈", fontsize=8.5, color=C_GREY, va="center")
    ax.add_patch(FancyArrowPatch((lx + 4.05, ly + 0.08), (lx + 4.55, ly + 0.08),
                                arrowstyle="-|>", mutation_scale=9, linewidth=1.2,
                                color=C_SKIP, shrinkA=0, shrinkB=0))
    ax.text(lx + 4.65, ly + 0.08, "跳跃连接", fontsize=8.5, color=C_GREY, va="center")

    fig.tight_layout(pad=0.2)
    DOCS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        path = DOCS / f"Transformer模型结构图.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
        print("saved", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
