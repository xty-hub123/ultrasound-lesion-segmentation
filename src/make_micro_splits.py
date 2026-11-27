"""为微单元生成 5 组下游训练 split。

条件（全部共用真实验证集 data/splits/busi_val.txt）:
- micro_real              真实训练集 517（基线）
- micro_real_repeat2      真实训练集重复 2 次（等样本量控制）
- micro_real_synth517     真实 517 + 合成 517
- micro_real_synth1034    真实 517 + 合成 1034
- micro_synth517          仅合成 517
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SPLITS = DATA / "splits"


def read_lines(path):
    return [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def synth_lines(dir_name):
    d = DATA / "BUSI_synth" / dir_name
    imgs = sorted((d / "images").glob("*.png"))
    return [f"BUSI_synth/{dir_name}/images/{p.name}\tBUSI_synth/{dir_name}/masks/{p.name}" for p in imgs]


def write(name, lines):
    out = SPLITS / f"{name}.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{name}: {len(lines)} 条 -> {out}")


def main():
    real = read_lines(SPLITS / "busi_train.txt")
    synth517 = synth_lines("synth517")
    synth1034 = synth_lines("synth1034")
    assert len(real) == 517, f"期望 517 条真实训练样本，实际 {len(real)}"
    assert len(synth517) == 517, f"synth517 数量异常: {len(synth517)}"
    assert len(synth1034) == 1034, f"synth1034 数量异常: {len(synth1034)}"

    write("micro_real", real)
    write("micro_real_repeat2", real + real)
    write("micro_real_synth517", real + synth517)
    write("micro_real_synth1034", real + synth1034)
    write("micro_synth517", synth517)


if __name__ == "__main__":
    main()
