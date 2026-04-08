"""
train_main.py — 主实验：byline 嵌入 + MLP + 加权损失

模型：4096 → 1024 → 128 → 2 (BatchNorm + ReLU + Dropout)
损失：CrossEntropyLoss(weight=[0.625, 2.5])，处理正负样本不平衡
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

# ============ 配置 ============
SEED = 479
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
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.net(x)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_and_evaluate(data_path, seed, device, results_dir):
    set_seed(seed)

    # 加载数据
    data = np.load(data_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    print(f"Train: {len(y_train)} (pos={y_train.sum()})  Test: {len(y_test)} (pos={y_test.sum()})")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=False,
    )

    model = MLPCongestion(input_dim=X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)
    )
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    history = {"train_loss": [], "auc": [], "f1": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
            total_loss += criterion(model(xb.detach()), yb).item() * len(yb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(X_test_t.to(device)), 1)[:, 1].cpu().numpy()
        preds = (probs > 0.5).astype(int)
        auc = roc_auc_score(y_test, probs)
        f1 = f1_score(y_test, preds, pos_label=1)
        history["train_loss"].append(total_loss / len(y_train))
        history["auc"].append(auc)
        history["f1"].append(f1)

    # 最终结果
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    report = classification_report(y_test, preds, target_names=["Non-Congestion", "Congestion"])

    # 保存图表
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history["train_loss"]); axes[0].set_title("Train Loss"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(history["auc"]); axes[1].set_title("ROC-AUC"); axes[1].set_ylim(0.5, 1); axes[1].grid(True, alpha=0.3)
    axes[2].plot(history["f1"]); axes[2].set_title("F1 (Congestion)"); axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(results_dir, "main_training_curves.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()

    # ROC + PR 曲线
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y_test, probs)
    axes[0].plot(fpr, tpr, lw=2); axes[0].plot([0,1],[0,1],"k--",lw=1)
    axes[0].set_title(f"ROC (AUC={auc:.4f})"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].grid(True, alpha=0.3)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    axes[1].plot(rec_arr, prec_arr, lw=2); axes[1].set_title(f"PR (AP={ap:.4f})"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path2 = os.path.join(results_dir, "main_roc_pr.png")
    plt.savefig(fig_path2, dpi=150, bbox_inches="tight")
    plt.close()

    # 打印结果
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn}  FP={fp}")
    print(f"  FN={fn}  TP={tp}")
    print(f"\n{report}")
    print(f"ROC-AUC: {auc:.4f}  F1: {f1:.4f}  AP: {ap:.4f}")
    print(f"Sensitivity: {tp/(tp+fn):.4f}  Specificity: {tn/(tn+fp):.4f}  Precision: {tp/(tp+fp):.4f}")
    print(f"\nFigures saved: {fig_path}, {fig_path2}")

    # 保存模型
    model_path = os.path.join(results_dir, "main_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved: {model_path}")

    return {"auc": auc, "f1": f1, "ap": ap, "cm": cm, "sens": tp/(tp+fn), "prec": tp/(tp+fp)}


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else SEED
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  Seed: {seed}")

    data_path = os.path.join(PROJECT_DIR, "data", "embeddings", "nangate45_congestion_byline.npz")
    results_dir = os.path.join(PROJECT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    train_and_evaluate(data_path, seed, device, results_dir)


if __name__ == "__main__":
    main()
