#!/usr/bin/env python3
"""Benchmark: TTFT comparison between standard and speculative prefill.

Measures time-to-first-token for both standard prefill (verifier only)
and speculative prefill (draft + verify).

Usage:
    python -m bench.benchmark_ttft \
        --draft meta-llama/Llama-3-8B \
        --verifier meta-llama/Llama-3-70B \
        --prompt-lengths 512 1024 2048 4096
"""

import argparse
import time
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from specprefill.scheduler import PrefillConfig
from specprefill.speculative_prefill import speculative_prefill, standard_prefill


def load_models(draft_name, verifier_name, dtype=torch.float16, device_map="auto"):
    print(f"loading draft model: {draft_name}")
    draft = AutoModelForCausalLM.from_pretrained(
        draft_name, torch_dtype=dtype, device_map=device_map
    )
    print(f"loading verifier model: {verifier_name}")
    verifier = AutoModelForCausalLM.from_pretrained(
        verifier_name, torch_dtype=dtype, device_map=device_map
    )
    tokenizer = AutoTokenizer.from_pretrained(verifier_name)
    return draft, verifier, tokenizer


def make_dummy_input(seq_len, vocab_size, device="cuda"):
    return torch.randint(0, vocab_size, (1, seq_len), device=device)


def run_benchmark(draft_model, verifier_model, prompt_lengths, num_runs=10, config=None, device="cuda"):
    if config is None:
        config = PrefillConfig(device=device)
    vocab_size = verifier_model.config.vocab_size

    for seq_len in prompt_lengths:
        print(f"\n--- prompt length: {seq_len} ---")
        std_times, spec_times = [], []

        for _ in range(num_runs):
            ids = make_dummy_input(seq_len, vocab_size, device)
            if device == "cuda":
                torch.cuda.synchronize()
            std_times.append(standard_prefill(ids, verifier_model))
            if device == "cuda":
                torch.cuda.synchronize()
            result = speculative_prefill(ids, draft_model, verifier_model, config)
            spec_times.append(result.ttft_ms)

        print(f"  standard:    mean={np.mean(std_times):.1f}ms")
        print(f"  specprefill: mean={np.mean(spec_times):.1f}ms")
        print(f"  speedup:     {np.mean(std_times)/np.mean(spec_times):.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", default="meta-llama/Llama-3-8B")
    parser.add_argument("--verifier", default="meta-llama/Llama-3-70B")
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = PrefillConfig(device=args.device)
    draft, verifier, _ = load_models(args.draft, args.verifier)
    run_benchmark(draft, verifier, args.prompt_lengths, args.num_runs, config, args.device)


if __name__ == "__main__":
    main()
