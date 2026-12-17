import argparse
import json
import os
import pickle
import random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.datasets import build_ioi_dataset, build_retrieval_dataset
from src.hooks import GPT2HookEngine
from src.patching import compute_wilcoxon_summary, evaluate_token_benchmark, run_head_patching


def main():
    parser = argparse.ArgumentParser(description="Causal Attribution Faithfulness Benchmark")
    parser.add_argument("--model", default="gpt2-medium")
    parser.add_argument("--n-ioi", type=int, default=500)
    parser.add_argument("--n-ret", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    engine = GPT2HookEngine(model)
    ioi_data = build_ioi_dataset(tokenizer, n_samples=args.n_ioi, seed=args.seed)
    ret_data = build_retrieval_dataset(tokenizer, n_samples=args.n_ret, num_keys=8, seed=args.seed)

    ioi_records = evaluate_token_benchmark(model, tokenizer, ioi_data, device)
    ret_records = evaluate_token_benchmark(model, tokenizer, ret_data, device)
    with open(os.path.join(args.output_dir, "token_benchmark_results.pkl"), "wb") as f:
        pickle.dump({"ioi": ioi_records, "retrieval": ret_records}, f)

    ioi_heads = run_head_patching(engine, tokenizer, ioi_data, device, n_prompts=args.n_heads)
    ret_heads = run_head_patching(engine, tokenizer, ret_data, device, n_prompts=args.n_heads)
    with open(os.path.join(args.output_dir, "head_patching_results.pkl"), "wb") as f:
        pickle.dump({"ioi": ioi_heads, "retrieval": ret_heads}, f)

    summary = {
        "model": args.model,
        "n_prompts": {"ioi": len(ioi_records), "retrieval": len(ret_records)},
        "head_patching_prompts": {"ioi": ioi_heads["n_prompts"], "retrieval": ret_heads["n_prompts"]},
        "significance": {
            "ioi": compute_wilcoxon_summary(ioi_records),
            "retrieval": compute_wilcoxon_summary(ret_records),
        },
    }
    with open(os.path.join(args.output_dir, "benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Benchmark complete. Outputs written to {args.output_dir}/")


if __name__ == "__main__":
    main()