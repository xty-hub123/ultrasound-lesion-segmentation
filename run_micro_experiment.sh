#!/usr/bin/env bash
# 微单元：BUSI mask-conditioned VAE 生成式增强，一键训练/生成/下游对照/汇总。
#
# 用法:
#   bash run_micro_experiment.sh
#
# 幂等：已完成的 VAE、合成数据、下游 run 会跳过。
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$HOME/miniforge3/envs/deepcre_tpm/bin/python" ]; then
  PY="$HOME/miniforge3/envs/deepcre_tpm/bin/python"
else
  PY=python3
fi
"$PY" -c "import torch, albumentations, scipy" >/dev/null 2>&1 || {
  echo "错误: $PY 缺少 torch/albumentations/scipy；请激活 deepcre_tpm 或设置 PYTHON" >&2
  exit 1
}

mkdir -p outputs/micro/{checkpoints,logs,figures,metrics} data/BUSI_synth
LOG=outputs/micro/logs/run_micro_experiment.log
exec > >(tee -a "$LOG") 2>&1

echo "===== $(date '+%F %T') 微实验开始 ====="
echo "Python: $PY"

# 1) mask-conditioned VAE
if [ ! -f outputs/micro/checkpoints/vae_busi_best.pth ] || [ ! -f outputs/micro/logs/vae_busi.csv ]; then
  echo "===== 1/5 训练 mask-conditioned VAE ====="
  "$PY" src/micro_vae.py train --epochs 150
else
  echo "[skip] VAE 已完成"
fi

# 2) 生成合成数据
GEN_OK=1
[ "$(find data/BUSI_synth/synth517/images -name '*.png' 2>/dev/null | wc -l)" -eq 517 ] || GEN_OK=0
[ "$(find data/BUSI_synth/synth1034/images -name '*.png' 2>/dev/null | wc -l)" -eq 1034 ] || GEN_OK=0
if [ "$GEN_OK" -eq 0 ]; then
  echo "===== 2/5 生成合成数据 ====="
  "$PY" src/micro_vae.py generate --n 517  --seed 101 --out data/BUSI_synth/synth517
  "$PY" src/micro_vae.py generate --n 1034 --seed 202 --out data/BUSI_synth/synth1034
else
  echo "[skip] 合成数据已存在"
fi

# 3) 审计（可重复运行，覆盖审计结果）
echo "===== 3/5 生成质量与泄漏审计 ====="
"$PY" src/micro_vae.py audit

# 4) 下游 5 组 × 3 seeds
echo "===== 4/5 生成微实验 split ====="
"$PY" src/make_micro_splits.py

CONDS=(real real_repeat2 real_synth517 real_synth1034 synth517)
SEEDS=(42 43 44)
TASKS=$(mktemp)
for cond in "${CONDS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    tag="micro_${cond}_s${seed}"
    if [ -f "outputs/micro/metrics/${tag}_test_summary.json" ]; then
      continue
    fi
    echo "$tag $cond $seed" >> "$TASKS"
  done
done

run_one() {
  tag="$1"; cond="$2"; seed="$3"
  split="data/splits/micro_${cond}.txt"
  if [ ! -f "outputs/micro/logs/${tag}.csv" ] || [ ! -f "outputs/micro/checkpoints/${tag}_best.pth" ]; then
    echo "[train] $tag"
    "$PY" src/train.py --dataset busi --model unet --base 32 --epochs 60 --patience 15 \
      --batch-size 16 --seed "$seed" --train-split "$split" --val-split data/splits/busi_val.txt \
      --tag "$tag" --out-dir outputs/micro > "outputs/micro/logs/${tag}.log" 2>&1
  fi
  echo "[eval ] $tag"
  "$PY" src/evaluate.py --checkpoint "outputs/micro/checkpoints/${tag}_best.pth" \
    --out-dir outputs/micro > "outputs/micro/logs/${tag}_eval.log" 2>&1
}
export -f run_one
export PY

if [ -s "$TASKS" ]; then
  echo "===== 下游训练/评估：$(wc -l < "$TASKS") 个 run，2 并发 ====="
  cat "$TASKS" | xargs -P 2 -n 3 bash -c 'run_one "$@"' _
else
  echo "[skip] 所有下游 run 已完成"
fi
rm -f "$TASKS"

# 完整性检查
missing=0
for cond in "${CONDS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    f="outputs/micro/metrics/micro_${cond}_s${seed}_test_summary.json"
    [ -f "$f" ] || { echo "缺少 $f"; missing=1; }
  done
done
if [ "$missing" -ne 0 ]; then
  echo "有 run 未完成，停止汇总。" >&2
  exit 1
fi

# 5) 汇总
echo "===== 5/5 汇总与作图 ====="
"$PY" src/summarize_micro.py

echo "完成。产出："
ls -1 outputs/micro/metrics/micro_comparison.json \
      outputs/micro/metrics/micro_comparison_table.md \
      outputs/micro/figures/micro_main_results.png \
      outputs/micro/figures/micro_delta_vs_controls.png \
      outputs/micro/figures/micro_per_image_delta.png \
      outputs/micro/figures/micro_training_curves.png \
      outputs/micro/figures/vae_samples.png \
      outputs/micro/figures/vae_reconstructions.png \
      outputs/micro/figures/vae_leakage_audit.png 2>/dev/null || true
echo "===== $(date '+%F %T') 微实验结束 ====="
