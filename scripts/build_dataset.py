"""
build_dataset.py — 将嵌入向量与GPL标签对应，构建训练集

嵌入来源：data/embeddings/hidden_states_byline.npz / hidden_states_whole.npz
标签来源：data/openroad_results/gcell_summary_full.csv
  - status = GPL_FAIL  → label = 1 (拥塞)
  - status = SUCCESS    → label = 0 (不拥塞)
  - status = SYNTH_FAIL → 排除（合成失败，无法进行布局，不参与训练）

输出：
  data/embeddings/nangate45_congestion_byline.npz
  data/embeddings/nangate45_congestion_whole.npz
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_RATIO = 0.2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
EMBED_DIR = os.path.join(DATA_DIR, "embeddings")
LABEL_CSV = os.path.join(DATA_DIR, "openroad_results", "gcell_summary_full.csv")


def build_key_map(npz_path):
    """从 .npz 构建 {(design, module): embedding} 映射"""
    data = np.load(npz_path, allow_pickle=True)
    key_map = {}
    for full_path in data.files:
        parts = full_path.split("/")
        # 路径格式: .../{tech}/{design}/{module}.v 或 .../{design}/{module}.v
        for i, p in enumerate(parts):
            if p.endswith(".v"):
                module = p.replace(".v", "")
                design = parts[i - 1] if i > 0 else ""
                if design:
                    key_map[(design, module)] = data[full_path]
                break
    return key_map


def main():
    # 1. 加载标签
    df = pd.read_csv(LABEL_CSV)
    print(f"CSV total: {len(df)}")
    print(f"Status: {df['status'].value_counts().to_dict()}")

    df_valid = df[df["status"] != "SYNTH_FAIL"].copy()
    df_valid["label"] = (df_valid["status"] == "GPL_FAIL").astype(int)
    print(f"After removing SYNTH_FAIL: {len(df_valid)}")
    print(f"Label 1 (congestion): {df_valid['label'].sum()}, Label 0 (non-congestion): {(df_valid['label']==0).sum()}")

    # 2. 加载嵌入
    for embed_name in ["byline", "whole"]:
        npz_path = os.path.join(EMBED_DIR, f"hidden_states_{embed_name}.npz")
        if not os.path.exists(npz_path):
            print(f"[SKIP] {npz_path} not found")
            continue

        key_map = build_key_map(npz_path)
        print(f"\n{embed_name} embeddings: {len(key_map)}")

        # 3. 匹配
        X_list, y_list = [], []
        unmatched = 0
        for _, row in df_valid.iterrows():
            key = (row["design"], row["module"])
            emb = key_map.get(key)
            if emb is not None:
                X_list.append(emb)
                y_list.append(row["label"])
            else:
                unmatched += 1

        X = np.stack(X_list).astype(np.float32)
        y = np.array(y_list, dtype=np.int64)
        print(f"  Matched: {len(y)}, Unmatched: {unmatched}")
        print(f"  Label 0: {(y==0).sum()}, Label 1: {(y==1).sum()}")

        # 4. 切分
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_RATIO, random_state=SEED, stratify=y
        )
        print(f"  Train: {len(y_train)} (pos={y_train.sum()})")
        print(f"  Test:  {len(y_test)} (pos={y_test.sum()})")

        # 5. 保存
        out_path = os.path.join(EMBED_DIR, f"nangate45_congestion_{embed_name}.npz")
        np.savez_compressed(out_path, X_train=X_train, y_train=y_train,
                            X_test=X_test, y_test=y_test)
        print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
