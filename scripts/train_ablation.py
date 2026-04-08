"""
train_ablation.py — 消融实验：三种基线方法

三个消融实验（与 train_main.py 的 byline+MLP+wtd 对比）：
  1. whole+MLP+wtd   — 消融：嵌入方式（整文件 vs 按行）
  2. byline+MLP+unwtd — 消融：损失函数（无加权 vs 加权）
  3. byline+Linear+wtd — 消融：网络结构（线性 vs MLP）

用法：
  python train_ablation.py <seed>
  python train_ablation.py 42          # 单个种子
  python train_ablation.py 42 --all   # 跑全部4个模型（含主实验）
"""

import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, precision_recall_curve,
    average_precision_score, roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

SEED_DEFAULT = 479
NUM_EPOCHS = 50
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLASS_WEIGHTS = [0.625, 2.5]

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(TRAIN_DIR, "..")


class MLPCongestion(nn.Module):
    def __init__(self, input_dim=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(1024, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2),
        )
    def forward(self, x): return self.net(x)


class LinearProbe(nn.Module):
    def __init__(self, input_dim=4096):
        super().__init__()
        self.fc = nn.Linear(input_dim, 2)
    def forward(self, x): return self.fc(x)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_eval(X_tr, y_tr, X_te, y_te, seed, model_fn, weighted, device):
    set_seed(seed)
    loader = DataLoader(TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long)),
        batch_size=BATCH_SIZE, shuffle=True)
    model = model_fn().to(device)
    crit = nn.CrossEntropyLoss(
        weight=torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)
    ) if weighted else nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    for ep in range(NUM_EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X_te, dtype=torch.float32).to(device)), 1)[:, 1].cpu().numpy()
    preds = (probs > 0.5).astype(int)
    auc = roc_auc_score(y_te, probs)
    cm = confusion_matrix(y_te, preds)
    tn, fp, fn, tp = cm.ravel()
    f1c = f1_score(y_te, preds, pos_label=1)
    f1nc = f1_score(y_te, preds, pos_label=0)
    return {
        "auc": auc, "f1c": f1c, "f1nc": f1nc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "sens": tp/(tp+fn), "prec": tp/(tp+fp),
        "probs": probs, "y_test": y_te,
    }


def plot_comparison(results_dict, out_path):
    """绘制四个模型的对比图"""
    names = list(results_dict.keys())
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]
    metrics = ["auc", "f1c", "sens", "prec"]
    metric_names = ["AUC", "F1 (Cong.)", "Sensitivity", "Precision"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics))
    w = 0.2
    for i, (name, color) in enumerate(zip(names, colors)):
        vals = [results_dict[name][m] for m in metrics]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=color, label=name, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.set_title("Ablation Study: Four-Model Comparison")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison figure saved: {out_path}")


def main():
    args = sys.argv[1:]
    seed = int(args[0]) if args else SEED_DEFAULT
    run_main = "--all" in args or "-a" in args

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  Seed: {seed}")

    data_bl = np.load(os.path.join(PROJECT_DIR, "data", "embeddings", "nangate45_congestion_byline.npz"))
    data_wh = np.load(os.path.join(PROJECT_DIR, "data", "embeddings", "nangate45_congestion_whole.npz"))

    configs = [
        ("whole+MLP(wtd)",     data_wh, MLPCongestion, True),
        ("byline+MLP(unwtd)", data_bl, MLPCongestion, False),
        ("byline+Linear(wtd)", data_bl, LinearProbe,    True),
    ]

    # 主实验（可选）
    if run_main:
        configs.insert(0, ("byline+MLP(wtd) [Ours]", data_bl, MLPCongestion, True))

    results_dir = os.path.join(PROJECT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    results = {}
    for name, data, mfn, wtd in configs:
        print(f"\n>>> {name}")
        r = train_eval(data["X_train"], data["y_train"],
                       data["X_test"],  data["y_test"],
                       seed, mfn, wtd, device)
        results[name] = r
        print(f"  AUC={r['auc']:.4f}  F1c={r['f1c']:.4f}  Prec={r['prec']:.4f}  "
              f"cm=[{r['tn']},{r['fp']},{r['fn']},{r['tp']}]")

    # 对比图
    plot_comparison(results, os.path.join(results_dir, "ablation_comparison.png"))

    # 汇总 CSV
    csv_path = os.path.join(results_dir, "ablation_results.csv")
    with open(csv_path, "w") as f:
        f.write("model,auc,f1_congestion,f1_noncongestion,tn,fp,fn,tp,sensitivity,precision\n")
        for name, r in results.items():
            f.write(f"{name},{r['auc']:.4f},{r['f1c']:.4f},{r['f1nc']:.4f},"
                    f"{r['tn']},{r['fp']},{r['fn']},{r['tp']},{r['sens']:.4f},{r['prec']:.4f}\n")
    print(f"\nResults CSV: {csv_path}")


if __name__ == "__main__":
    main()
