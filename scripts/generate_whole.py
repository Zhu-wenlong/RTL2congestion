"""
generate_whole.py — 整文件分 chunk 编码，取全局 mean pooling

方法：将 Verilog 文件按固定行数分 chunk，每个 chunk 整体过模型，
     累加所有 token 的 hidden states 后除以总 token 数。
注意：长行贡献更多 token，在平均池化中占主导地位（这是 baseline）。

输入：data/verilog_source/nangate45/ 下的 .v 文件
输出：data/embeddings/hidden_states_whole.npz
"""

import os
import glob
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============ 配置 ============
EMBEDDING_DIM = 4096
CHUNK_LINES = 32
MAX_TOKENS = 8192
DEVICE = "cuda:0"
MODEL_PATH = "/workspace/hf_cache/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"

VERILOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "verilog_source")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "embeddings", "hidden_states_whole.npz")


def read_file(path, encoding="iso-8859-1"):
    with open(path, "r", encoding=encoding) as f:
        return f.read()


def main():
    print(f"CUDA available: {torch.cuda.is_available()}, device: {DEVICE}", flush=True)

    verilog_files = sorted(glob.glob(os.path.join(VERILOG_DIR, "*", "*.v")))
    print(f"Total Verilog files: {len(verilog_files)}", flush=True)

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

    results = {}
    pbar = tqdm(verilog_files, desc="Processing")

    for verilog_file_path in pbar:
        try:
            verilog_code = read_file(verilog_file_path)
            code_lines = verilog_code.split("\n")

            split_factor = 1
            success = False

            while not success:
                try:
                    if split_factor > len(code_lines) or split_factor > 64:
                        raise RuntimeError("Unable to process input due to excessive memory requirements.")

                    chunk_size = max(1, len(code_lines) // split_factor)
                    line_chunks = [
                        code_lines[i : i + chunk_size]
                        for i in range(0, len(code_lines), chunk_size)
                    ]

                    cumulative_sum = None
                    cumulative_count = 0

                    with torch.no_grad():
                        for line_chunk in line_chunks:
                            chunk_text = "\n".join(line_chunk)
                            inputs = tokenizer(
                                chunk_text, return_tensors="pt",
                                truncation=True, max_length=MAX_TOKENS
                            ).to(DEVICE)
                            outputs = model(
                                input_ids=inputs["input_ids"],
                                attention_mask=inputs["attention_mask"],
                                output_hidden_states=True,
                            )
                            hidden_states = outputs.hidden_states[-1]

                            attn_mask = inputs["attention_mask"].unsqueeze(-1)
                            masked_hs = hidden_states * attn_mask
                            sum_hs = masked_hs.sum(dim=1)
                            valid_cnt = attn_mask.sum(dim=1)

                            if cumulative_sum is None:
                                cumulative_sum = sum_hs.cpu()
                                cumulative_count = valid_cnt.cpu()
                            else:
                                cumulative_sum += sum_hs.cpu()
                                cumulative_count += valid_cnt.cpu()

                            del inputs, outputs, hidden_states

                    cumulative_count = cumulative_count.clamp(min=1e-9)
                    pooled = cumulative_sum / cumulative_count  # ★ 全局 token 级平均
                    if projection is not None:
                        pooled = projection(pooled.to(torch.bfloat16).to(DEVICE)).float().cpu().squeeze()
                    else:
                        pooled = pooled.squeeze()

                    results[verilog_file_path] = pooled.numpy()
                    success = True

                except RuntimeError as e:
                    if "CUDA out of memory" in str(e):
                        torch.cuda.empty_cache()
                        split_factor *= 2
                    else:
                        raise e

            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  [ERROR] {verilog_file_path}: {e}", flush=True)
            results[verilog_file_path] = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    np.savez_compressed(OUTPUT_PATH, **results)
    print(f"\nSaved {len(results)} embeddings to {OUTPUT_PATH}")
    print(f"Embedding dim: {EMBEDDING_DIM}")


if __name__ == "__main__":
    main()
