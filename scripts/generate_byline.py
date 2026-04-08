"""
generate_byline.py — 按行提取Verilog嵌入并聚合

方法：逐行通过Qwen3-8B编码 → 每行取mean pooling → 所有行取平均
优点：每行等权重贡献，防止长行主导最终嵌入

输入：data/verilog_source/nangate45/ 下的 .v 文件
输出：data/embeddings/hidden_states_byline.npz
"""

import os
import sys
import glob
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============ 配置 ============
EMBEDDING_DIM = 4096
LINE_BATCH_SIZE = 32
MAX_TOKENS = 4096
DEVICE = "cuda:0"
MODEL_PATH = "/workspace/hf_cache/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"

VERILOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "verilog_source")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "embeddings", "hidden_states_byline.npz")


def read_file(path, encoding="iso-8859-1"):
    with open(path, "r", encoding=encoding) as f:
        return f.read()


def process_batch(batch_lines, tokenizer, model, projection, device):
    """对一批行各自编码，返回每行的 pooled embedding"""
    with torch.no_grad():
        inputs = tokenizer(
            batch_lines, return_tensors="pt", padding=True,
            truncation=True, max_length=MAX_TOKENS
        ).to(device)
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states[-1]  # [batch, seq, hidden]
        attn_mask = inputs["attention_mask"].unsqueeze(-1)
        masked_hs = hidden_states * attn_mask
        sum_hs = masked_hs.sum(dim=1)
        valid_cnt = attn_mask.sum(dim=1).clamp(min=1e-9)
        batch_pooled = sum_hs / valid_cnt  # [batch, hidden]
        if projection is not None:
            batch_pooled = projection(batch_pooled.to(torch.bfloat16)).float()
        result = [batch_pooled[i].cpu() for i in range(batch_pooled.shape[0])]
        del inputs, outputs, hidden_states
        return result


def main():
    print(f"CUDA available: {torch.cuda.is_available()}, device: {DEVICE}", flush=True)

    # 收集所有 .v 文件
    verilog_files = sorted(glob.glob(os.path.join(VERILOG_DIR, "*", "*.v")))
    print(f"Total Verilog files: {len(verilog_files)}", flush=True)

    # 加载模型
    print("Loading model...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    with torch.no_grad():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16
        ).to(DEVICE)
    model.eval()

    hidden_size = model.config.hidden_size
    projection = None
    if hidden_size != EMBEDDING_DIM:
        projection = torch.nn.Linear(hidden_size, EMBEDDING_DIM, bias=False).to(DEVICE).to(torch.bfloat16)
        torch.nn.init.xavier_uniform_(projection.weight)

    # 逐文件处理
    results = {}
    pbar = tqdm(verilog_files, desc="Processing")

    for verilog_file_path in pbar:
        try:
            verilog_code = read_file(verilog_file_path)
            code_lines = [line for line in verilog_code.split("\n") if line.strip()]
            num_lines = len(code_lines)
            line_embeddings = []

            for batch_start in range(0, num_lines, LINE_BATCH_SIZE):
                batch_lines = code_lines[batch_start : batch_start + LINE_BATCH_SIZE]
                try:
                    line_embeddings.extend(
                        process_batch(batch_lines, tokenizer, model, projection, DEVICE)
                    )
                except RuntimeError as e:
                    if "CUDA out of memory" in str(e):
                        torch.cuda.empty_cache()
                        for single_line in batch_lines:
                            try:
                                pooled = process_batch([single_line], tokenizer, model, projection, DEVICE)[0]
                                line_embeddings.append(pooled)
                            except RuntimeError:
                                torch.cuda.empty_cache()
                                line_embeddings.append(torch.zeros(EMBEDDING_DIM))
                    else:
                        raise e
                torch.cuda.empty_cache()

            line_embeddings = torch.stack(line_embeddings)
            module_embedding = line_embeddings.mean(dim=0)  # ★ 行等权重平均
            results[verilog_file_path] = module_embedding.numpy()

        except Exception as e:
            print(f"  [ERROR] {verilog_file_path}: {e}", flush=True)
            results[verilog_file_path] = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    # 保存
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    np.savez_compressed(OUTPUT_PATH, **results)
    print(f"\nSaved {len(results)} embeddings to {OUTPUT_PATH}")
    print(f"Embedding dim: {EMBEDDING_DIM}")


if __name__ == "__main__":
    main()
