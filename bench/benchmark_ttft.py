#!/usr/bin/env python3
"""Benchmark: TTFT comparison between standard and speculative prefill.

Measures time-to-first-token distributions across a range of prompt
lengths for both standard prefill (verifier only) and speculative
prefill (draft + verify). Outputs a summary table with percentile
breakdowns.

Usage:
    python -m bench.benchmark_ttft \
        --draft meta-llama/Llama-3-8B \
        --verifier meta-llama/Llama-3-70B \
        --prompt-lengths 512 1024 2048 4096 \
        --num-runs 20
"""

import argparse
import json
import time
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# add parent dir to path so we can import specprefill
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from specprefill.scheduler import PrefillConfig
from specprefill.speculative_prefill import speculative_prefill, standard_prefill


def load_models(
    draft_name: str,
    verifier_name: str,
    dtype: torch.dtype = torch.float16,
    device_map: str = "auto",
):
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


def make_dummy_input(seq_len: int, vocab_size: int, device: str = "cuda") -> torch.Tensor:
    """Generate random token ids for benchmarking."""
    return torch.randint(0, vocab_size, (1, seq_len), device=device)


def percentiles(values: list[float]) -> dict:
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def run_benchmark(
    draft_model,
    verifier_model,
    prompt_lengths: list[int],
    num_runs: int = 20,
    warmup_runs: int = 3,
    config: Optional[PrefillConfig] = None,
    device: str = "cuda",
):
    if config is None:
        config = PrefillConfig(device=device)

    vocab_size = verifier_model.config.vocab_size
    results = {}

    for seq_len in prompt_lengths:
        print(f"\n--- prompt length: {seq_len} tokens ---")

        standard_times = []
        spec_times = []
        acceptance_rates = []

        # warmup
        print(f"  warming up ({warmup_runs} runs)...")
        for _ in range(warmup_runs):
            ids = make_dummy_input(seq_len, vocab_size, device)
            standard_prefill(ids, verifier_model)
            speculative_prefill(ids, draft_model, verifier_model, config)
            if device == "cuda":
                torch.cuda.synchronize()

        # actual runs
        print(f"  benchmarking ({num_runs} runs)...")
        for run_idx in range(num_runs):
            ids = make_dummy_input(seq_len, vocab_size, device)

            # standard prefill
            if device == "cuda":
                torch.cuda.synchronize()
            ttft_std = standard_prefill(ids, verifier_model)
            if device == "cuda":
                torch.cuda.synchronize()
            standard_times.append(ttft_std)

            # speculative prefill
            if device == "cuda":
                torch.cuda.synchronize()
            result = speculative_prefill(ids, draft_model, verifier_model, config)
            if device == "cuda":
                torch.cuda.synchronize()
            spec_times.append(result.ttft_ms)
            acceptance_rates.append(result.acceptance_rate)

            if (run_idx + 1) % 5 == 0:
                print(f"    run {run_idx + 1}/{num_runs}")

        results[seq_len] = {
            "standard": percentiles(standard_times),
            "speculative": percentiles(spec_times),
            "acceptance_rate": percentiles(acceptance_rates),
            "speedup": {
                "mean": np.mean(standard_times) / np.mean(spec_times),
                "p50": np.median(standard_times) / np.median(spec_times),
            },
        }

        # print summary
        std_p = results[seq_len]["standard"]
        spec_p = results[seq_len]["speculative"]
        speedup = results[seq_len]["speedup"]["mean"]
        print(f"  standard  — p50: {std_p['p50']:.1f}ms  p95: {std_p['p95']:.1f}ms")
        print(f"  specPrefill — p50: {spec_p['p50']:.1f}ms  p95: {spec_p['p95']:.1f}ms")
        print(f"  speedup: {speedup:.2f}x  acceptance: {np.mean(acceptance_rates):.1%}")

    return results


def print_table(results: dict):
    """Print markdown-formatted results table."""
    print("\n## TTFT Benchmark Results\n")
    print("| Prompt Length | Method | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |")
    print("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

    for seq_len in sorted(results.keys()):
        r = results[seq_len]
        std = r["standard"]
        spec = r["speculative"]
        speedup = r["speedup"]["mean"]

        print(
            f"| {seq_len} | Standard | "
            f"{std['p50']:.1f} | {std['p90']:.1f} | {std['p95']:.1f} | "
            f"{std['p99']:.1f} | {std['mean']:.1f} |"
        )
        print(
            f"| {seq_len} | SpecPrefill | "
            f"{spec['p50']:.1f} | {spec['p90']:.1f} | {spec['p95']:.1f} | "
            f"{spec['p99']:.1f} | {spec['mean']:.1f} |"
        )
        print(
            f"| {seq_len} | **Speedup** | "
            f"**{speedup:.2f}x** | | | | |"
        )

    print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark speculative prefill TTFT")
    parser.add_argument("--draft", type=str, default="meta-llama/Llama-3-8B",
                        help="Draft model name or path")
    parser.add_argument("--verifier", type=str, default="meta-llama/Llama-3-70B",
                        help="Verifier model name or path")
    parser.add_argument("--prompt-lengths", type=int, nargs="+",
                        default=[512, 1024, 2048, 4096],
                        help="Prompt lengths to benchmark")
    parser.add_argument("--num-runs", type=int, default=20,
                        help="Number of benchmark runs per prompt length")
    parser.add_argument("--warmup-runs", type=int, default=3,
                        help="Number of warmup runs before benchmarking")
    parser.add_argument("--chunk-size", type=int, default=128,
                        help="Draft chunk size")
    parser.add_argument("--threshold", type=float, default=0.92,
                        help="Acceptance threshold for verification")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save JSON results")
    args = parser.parse_args()

    config = PrefillConfig(
        draft_chunk_size=args.chunk_size,
        acceptance_threshold=args.threshold,
        device=args.device,
    )

    draft, verifier, tokenizer = load_models(args.draft, args.verifier)

    results = run_benchmark(
        draft, verifier,
        prompt_lengths=args.prompt_lengths,
        num_runs=args.num_runs,
        warmup_runs=args.warmup_runs,
        config=config,
        device=args.device,
    )

    print_table(results)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"results saved to {out_path}")


if __name__ == "__main__":
    main()
