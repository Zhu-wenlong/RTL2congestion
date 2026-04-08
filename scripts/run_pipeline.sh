#!/bin/bash
# run_pipeline.sh — 一键复现完整实验流程
# 用法: bash run_pipeline.sh [seed]
# 示例: bash run_pipeline.sh 479

set -e

SEED=${1:-479}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo "  RTL Congestion Prediction — Full Pipeline"
echo "  Seed: $SEED"
echo "============================================"

echo ""
echo "[Step 1/4] Building dataset (embeddings + labels)..."
python3 build_dataset.py

echo ""
echo "[Step 2/4] Training main model (byline+MLP+wtd)..."
python3 train_main.py "$SEED"

echo ""
echo "[Step 3/4] Running ablation experiments (3 baselines)..."
python3 train_ablation.py "$SEED" --all

echo ""
echo "[Step 4/4] Done! Results in ../results/"
ls -lh ../results/

echo ""
echo "============================================"
echo "  Pipeline complete!"
echo "============================================"
