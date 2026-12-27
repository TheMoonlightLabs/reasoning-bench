#!/usr/bin/env python3
"""
reasoning-bench CLI
Reproducible frontier AI inference latency and reasoning-token split benchmark.
"""

import argparse
import json
import sys
import os

from reasoning_bench.metrics import StreamMetrics, ReasoningStreamParser
from reasoning_bench.client import run_benchmark_request, run_benchmark_suite


STANDARD_REASONING_PROMPTS = [
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Think step by step.",
    "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Explain your reasoning.",
    "Solve the cryptarithm: SEND + MORE = MONEY. Provide step by step deduction for each letter value."
]


def main():
    parser = argparse.ArgumentParser(
        prog="reasoning-bench",
        description="Benchmark TTFT, TTFRT, TTFCT, and tail ITL for reasoning LLMs."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run benchmark against an inference endpoint")
    run_parser.add_argument("--endpoint", default="http://localhost:8000/v1", help="Inference API base URL")
    run_parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-8B", help="Model name")
    run_parser.add_argument("--concurrency", type=int, default=1, help="Concurrent client requests")
    run_parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"), help="API Key (optional)")
    run_parser.add_argument("--output", default="benchmark_report.json", help="Output JSON path")
    run_parser.add_argument("--prompt", action="append", help="Custom prompt (can specify multiple)")

    # Parse args
    args = parser.parse_args()

    if args.command == "run":
        prompts = args.prompt if args.prompt else STANDARD_REASONING_PROMPTS
        print(f"Running reasoning-bench suite against {args.endpoint} (model: {args.model})...")
        print(f"Total requests: {len(prompts)} | Concurrency: {args.concurrency}")

        results = run_benchmark_suite(
            endpoint_url=args.endpoint,
            model=args.model,
            prompts=prompts,
            concurrency=args.concurrency,
            api_key=args.api_key
        )

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        summary = results["suite_summary"]
        print("\n=== Benchmark Summary ===")
        print(f"Successful: {summary['successful_requests']}/{summary['total_requests']}")
        print(f"Total Duration: {summary['total_duration_s']}s")
        print(f"Total Tokens: {summary['total_tokens']} (Reasoning: {summary['total_reasoning_tokens']}, Content: {summary['total_content_tokens']})")
        print(f"Throughput: {summary['aggregate_tps']} tok/s")
        print(f"Mean TTFT: {summary['mean_ttft_ms']} ms")
        print(f"Mean TTFRT (Reasoning): {summary['mean_ttfrt_ms']} ms")
        print(f"Mean TTFCT (Content): {summary['mean_ttfct_ms']} ms")
        print(f"Mean ITL p95: {summary['mean_itl_p95_ms']} ms")
        print(f"\nFull detailed telemetry written to: {args.output}")


if __name__ == "__main__":
    main()
