#!/usr/bin/env bash
# 断点续跑：只补缺失的训练与评估，最后自动生成报告/PPT。
#
# 用法:
#   bash resume_transformer.sh --dry-run   # 只查看哪些已完成、哪些待跑
#   bash resume_transformer.sh             # 实际续跑
#
# 判定规则:
#   - 训练完成 = outputs/logs/{tag}.csv 且 outputs/checkpoints/{tag}_best.pth 都存在
#     （train.py 只在训练结束时写 CSV；只有 checkpoint 没有 CSV 视为中断，会重跑）
#   - 评估完成 = outputs/metrics/{tag}_test_summary.json 存在
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
fi

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$HOME/miniforge3/envs/deepcre_tpm/bin/python" ]; then
  PY="$HOME/miniforge3/envs/deepcre_tpm/bin/python"
else
  PY=python3
fi

if ! "$PY" -c "import torch, albumentations, docx" >/dev/null 2>&1; then
  echo "错误: $PY 缺少 torch/albumentations/python-docx；请激活 deepcre_tpm 或设置 PYTHON" >&2
  exit 1
fi

LOG=outputs/logs/resume_transformer.log
mkdir -p outputs/logs outputs/checkpoints outputs/metrics outputs/figures

RUNS=(
  "tunet_busi|--dataset busi --model tunet --tag tunet_busi"
  "tunet_tn3k|--dataset tn3k --model tunet --tag tunet_tn3k"
  "tunet1l_tn3k|--dataset tn3k --model tunet --tf-layers 1 --tag tunet1l_tn3k"
  "tunet4l_tn3k|--dataset tn3k --model tunet --tf-layers 4 --tag tunet4l_tn3k"
  "tunetnopos_tn3k|--dataset tn3k --model tunet --no-pos-enc --tag tunetnopos_tn3k"
  "convcap_tn3k|--dataset tn3k --model convcap --tag convcap_tn3k"
)

train_done() {
  [ -f "outputs/logs/$1.csv" ] && [ -f "outputs/checkpoints/$1_best.pth" ]
}

eval_done() {
  [ -f "outputs/metrics/$1_test_summary.json" ]
}

run() {
  echo ""
  echo "===== $(date '+%F %T') | $* ====="
  "$@" 2>&1 | tee -a "$LOG"
}

echo "Python: $PY"
echo "断点状态："
printf "%-20s %-12s %-12s\n" "tag" "train" "eval"
for entry in "${RUNS[@]}"; do
  IFS='|' read -r tag _args <<< "$entry"
  if train_done "$tag"; then t="done"; else t="pending"; fi
  if eval_done "$tag"; then e="done"; else e="pending"; fi
  printf "%-20s %-12s %-12s\n" "$tag" "$t" "$e"
done

if pgrep -f "[r]un_transformer.sh" >/dev/null; then
  echo ""
  echo "检测到 run_transformer.sh 仍在运行，为避免重复训练，本次不启动新任务。"
  echo "进度: tail -f outputs/logs/run_transformer_nohup.log"
  exit 0
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "[dry-run] 将执行以下缺失步骤："
  for entry in "${RUNS[@]}"; do
    IFS='|' read -r tag args <<< "$entry"
    if ! train_done "$tag"; then
      echo "  TRAIN  $tag : $PY src/train.py $args"
    fi
    if ! eval_done "$tag"; then
      echo "  EVAL   $tag : $PY src/evaluate.py --checkpoint outputs/checkpoints/${tag}_best.pth"
    fi
  done
  echo "  FINAL  : bash finalize_deliverables.sh（若 watch_and_finalize.sh 不在运行）"
  exit 0
fi

echo ""
echo "开始补齐缺失训练..."
for entry in "${RUNS[@]}"; do
  IFS='|' read -r tag args <<< "$entry"
  if train_done "$tag"; then
    echo "[skip train] $tag"
    continue
  fi
  echo "[train] $tag"
  # shellcheck disable=SC2086
  run "$PY" src/train.py $args
done

echo ""
echo "开始补齐缺失评估..."
for entry in "${RUNS[@]}"; do
  IFS='|' read -r tag _args <<< "$entry"
  if eval_done "$tag"; then
    echo "[skip eval] $tag"
    continue
  fi
  echo "[eval] $tag"
  run "$PY" src/evaluate.py --checkpoint "outputs/checkpoints/${tag}_best.pth"
done

echo ""
if pgrep -f "[w]atch_and_finalize.sh" >/dev/null; then
  echo "watch_and_finalize.sh 仍在运行；6 组评估完成后它会自动生成报告/PPT。"
else
  echo "未检测到 watcher，直接生成最终交付物..."
  bash finalize_deliverables.sh
fi
echo "续跑流程结束。"
