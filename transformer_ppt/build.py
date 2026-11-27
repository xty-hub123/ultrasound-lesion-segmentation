# -*- coding: utf-8 -*-
"""Write the 12 SVG pages to svg_output/."""
import importlib
import os
import sys

from common import footer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "svg_output")
os.makedirs(OUT, exist_ok=True)

MODULES = ["s01_04", "s05_08", "s09_12"]
NAMES = {
    "s01_cover": "01_cover.svg",
    "s02_background": "02_background.svg",
    "s03_question": "03_question.svg",
    "s04_method": "04_method.svg",
    "s05_setup": "05_setup.svg",
    "s06_main": "06_main_results.svg",
    "s07_ablation": "07_ablation.svg",
    "s08_paired": "08_paired.svg",
    "s09_token": "09_token_dilution.svg",
    "s10_cost": "10_cost_conditions.svg",
    "s11_micro": "11_micro_unit.svg",
    "s12_conclusion": "12_conclusion.svg",
}


def main(only=None):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    funcs = {}
    for mod in MODULES:
        m = importlib.import_module(mod)
        for fname in dir(m):
            if fname.startswith("s") and callable(getattr(m, fname)):
                funcs[fname] = getattr(m, fname)
    written = []
    for fname, outname in NAMES.items():
        if fname not in funcs:
            print("missing", fname)
            continue
        if only and fname not in only:
            continue
        content = funcs[fname]()
        page_no = int(outname[:2])
        content = content.replace("</svg>", footer(page_no) + "\n</svg>")
        path = os.path.join(OUT, outname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        written.append(outname)
    print(f"wrote {len(written)} svg files")
    for w in written:
        print(" ", w)


if __name__ == "__main__":
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    main(only)
