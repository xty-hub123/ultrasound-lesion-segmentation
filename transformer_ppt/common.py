# -*- coding: utf-8 -*-
"""Shared SVG helpers for the Transformer bottleneck deck.

Canvas: 1280 x 720 (16:9). Transparent content layer; the NMU template
supplies the background/master. Palette is low-saturation Morandi.
"""
from html import escape

W, H = 1280, 720
TOTAL = 12

# Morandi palette
INK      = "#2F3E46"
NAVY     = "#3E5A66"
BLUE     = "#6F879C"
STEEL    = "#8FA3B8"
GREEN    = "#9DB5A4"
MAUVE    = "#B7A3B6"
ORANGE   = "#D8A48F"
PALE     = "#EEF2F4"
PALE2    = "#E4EAED"
WHITE    = "#FFFFFF"
GREY     = "#6B7785"
LGREY    = "#D5DEE3"
MGREY    = "#AEBCC9"
RED      = "#A66A62"
REDPALE  = "#F6E9E7"
SAGE     = "#5F7F6E"
SAGEPALE = "#EAF0EC"
BG       = "#F4F5F6"

BODY = "Microsoft YaHei"
NUM  = "Arial"

MARGIN_L, MARGIN_R = 64, 1216
CONTENT_W = MARGIN_R - MARGIN_L


def esc(s):
    return escape(str(s), quote=True)


def T(x, y, s, size=18, color=INK, weight=400, anchor="start",
      opacity=1, family=BODY, italic=False):
    style = f'font-family="{family}" font-size="{size}" fill="{color}"'
    if weight != 400:
        style += f' font-weight="{weight}"'
    if anchor != "start":
        style += f' text-anchor="{anchor}"'
    if opacity != 1:
        style += f' fill-opacity="{opacity}"'
    if italic:
        style += ' font-style="italic"'
    return f'<text x="{x}" y="{y}" {style}>{esc(s)}</text>'


def N(x, y, s, size=36, color=NAVY, weight=700, anchor="start", opacity=1):
    return T(x, y, s, size=size, color=color, weight=weight,
             anchor=anchor, opacity=opacity, family=NUM)


def R(x, y, w, h, fill=WHITE, op=1, stroke=None, sw=1, rx=0):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"'
    if op != 1:
        s += f' fill-opacity="{op}"'
    if stroke:
        s += f' stroke="{stroke}" stroke-width="{sw}"'
    return s + "/>"


def L(x1, y1, x2, y2, color=LGREY, sw=1, op=1):
    s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"'
    if op != 1:
        s += f' stroke-opacity="{op}"'
    return s + "/>"


def C(cx, cy, r, fill="none", stroke=None, sw=1, op=1, fill_op=None):
    s = f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"'
    if fill_op is not None:
        s += f' fill-opacity="{fill_op}"'
    if op != 1:
        s += f' opacity="{op}"'
    if stroke:
        s += f' stroke="{stroke}" stroke-width="{sw}"'
    return s + "/>"


def PATH(d, fill="none", stroke=BLUE, sw=2, cap="round", join="round", op=1):
    s = f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}" stroke-linejoin="{join}"'
    if op != 1:
        s += f' opacity="{op}"'
    return s + "/>"


def bg():
    """Light gray base + subtle grid + concentric arcs."""
    return "\n".join([R(0, 0, W, H, BG, 1, None, 0, 0), grid(), arcs()])


def grid():
    """Subtle background grid."""
    out = []
    for x in range(0, W + 1, 40):
        out.append(L(x, 0, x, H, "#FFFFFF", 1, 0.35))
    for y in range(0, H + 1, 40):
        out.append(L(0, y, W, y, "#FFFFFF", 1, 0.35))
    return "\n".join(out)


def arcs():
    """Concentric arcs in the top-right, low opacity."""
    out = []
    for r in (210, 270, 330, 390):
        out.append(C(1150, 80, r, "none", STEEL, 1.2, 0.16))
    return "\n".join(out)


def panel(x, y, w, h, kind="white", rx=12):
    if kind == "white":
        return R(x, y, w, h, WHITE, 0.96, LGREY, 1, rx)
    if kind == "tint":
        return R(x, y, w, h, PALE, 0.96, None, 0, rx)
    if kind == "tint2":
        return R(x, y, w, h, PALE2, 0.96, None, 0, rx)
    if kind == "navy":
        return R(x, y, w, h, NAVY, 1, None, 0, rx)
    if kind == "red":
        return R(x, y, w, h, REDPALE, 0.96, None, 0, rx)
    if kind == "sage":
        return R(x, y, w, h, SAGEPALE, 0.96, None, 0, rx)
    return R(x, y, w, h, WHITE, 0.96, LGREY, 1, rx)


def card(x, y, w, h, kind="white", rx=12):
    """Panel with a very light offset shadow (PPT-friendly)."""
    return "\n".join([
        R(x + 3, y + 3, w, h, "#DDE3E6", 0.55, None, 0, rx),
        panel(x, y, w, h, kind, rx),
    ])


def header(section, title, page, lead=None):
    out = []
    out.append(T(MARGIN_L, 121, section, 12, BLUE, 700))
    out.append(T(MARGIN_L, 158, title, 30, INK, 700))
    out.append(L(MARGIN_L, 173, MARGIN_R, 173, "#C9D6E2", 1))
    out.append(C(MARGIN_R, 173, 3, BLUE))
    if lead:
        out.append(T(MARGIN_L, 196, lead, 13.5, GREY))
    return "\n".join(out)


def footer(page):
    out = []
    out.append(T(MARGIN_L, 704, "TRANSFORMER BOTTLENECK  ·  ULTRASOUND SEGMENTATION", 9, GREY, 400, opacity=0.85))
    out.append(T(640, 704, "——   只改一处，回答一个条件性问题   ——", 9, GREY, 400, anchor="middle", opacity=0.9))
    out.append(T(MARGIN_R, 704, f"{page:02d} / {TOTAL:02d}", 9, GREY, 400, anchor="end", opacity=0.9))
    return "\n".join(out)


def takeaway(text, y=628, accent=BLUE, fill=PALE, color=INK, size=14):
    out = []
    out.append(R(MARGIN_L, y, CONTENT_W, 40, fill, 0.96, None, 0, 6))
    out.append(R(MARGIN_L, y, 4, 40, accent, 1, None, 0, 2))
    out.append(T(MARGIN_L + 20, y + 26, text, size, color, 700))
    return "\n".join(out)


def source(text, y=686):
    return T(MARGIN_L, y, text, 9, GREY, 400)


def chip(x, y, text, w=None, h=24, fill=PALE2, color=BLUE, size=11.5, weight=700):
    if w is None:
        w = max(52, int(len(text) * size * 0.95) + 22)
    out = [R(x, y, w, h, fill, 0.95, None, 0, h / 2)]
    out.append(T(x + w / 2, y + h / 2 + size * 0.36, text, size, color, weight, anchor="middle"))
    return "\n".join(out)


def badge(x, y, num, size=24, fill=BLUE, color=WHITE, r=13):
    out = [C(x + r, y + r, r, fill)]
    out.append(T(x + r, y + r + size * 0.34, num, size * 0.62, color, 700, anchor="middle", family=NUM))
    return "\n".join(out)


def hairline(x1, x2, y, color=LGREY, op=0.9):
    return L(x1, y, x2, y, color, 1, op)


def arrow_h(x, y, w, color=BLUE, sw=1.6):
    return "\n".join([
        L(x, y, x + w - 8, y, color, sw),
        PATH(f"M{x+w-15},{y-4} L{x+w-6},{y} L{x+w-15},{y+4}", "none", color, sw),
    ])


def arrow_v(x, y, h, color=BLUE, sw=1.6):
    return "\n".join([
        L(x, y, x, y + h - 8, color, sw),
        PATH(f"M{x-4},{y+h-15} L{x},{y+h-6} L{x+4},{y+h-15}", "none", color, sw),
    ])


def bullet(x, y, text, size=14, color=INK, marker=BLUE, width=None):
    out = [R(x, y - size * 0.62, 5, 5, marker, 1, None, 0, 1)]
    out.append(T(x + 14, y, text, size, color, 400))
    return "\n".join(out)


def svg(body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" '
            'viewBox="0 0 1280 720">\n' + body + '\n</svg>\n')


def bar_h(x, y, w, h, color, op=1, rx=3):
    return R(x, y, w, h, color, op, None, 0, rx)


def table(x, y, w, col_widths, headers, rows, row_h=28, header_fill=PALE2,
          font_size=11, header_size=11, highlight_rows=None):
    """Simple vector table. col_widths sum should equal w."""
    out = []
    total_w = sum(col_widths)
    scale = w / total_w
    widths = [cw * scale for cw in col_widths]
    out.append(R(x, y, w, row_h, header_fill, 1, None, 0, 5))
    cx = x
    for cw, head in zip(widths, headers):
        out.append(T(cx + cw / 2, y + row_h / 2 + header_size * 0.36, head,
                     header_size, NAVY, 700, anchor="middle"))
        cx += cw
    yy = y + row_h
    for ridx, row in enumerate(rows):
        fill = "#FAFBFB" if ridx % 2 == 0 else WHITE
        if highlight_rows and ridx in highlight_rows:
            fill = "#F1EDF1"
        out.append(R(x, yy, w, row_h, fill, 1, LGREY, 0.8))
        cx = x
        for cidx, (cw, cell) in enumerate(zip(widths, row)):
            weight = 700 if highlight_rows and ridx in highlight_rows else 400
            out.append(T(cx + cw / 2, yy + row_h / 2 + font_size * 0.36, str(cell),
                         font_size, INK, weight, anchor="middle"))
            cx += cw
        yy += row_h
    return "\n".join(out)
