# reasoning-bench: Frontier AI Inference & Reasoning Latency Benchmark

Reproducible, production-grade inference benchmarking tool built specifically for reasoning models (DeepSeek-R1, Qwen3, o1/o3-style chain-of-thought).

Standard LLM benchmarkers (like LLMPerf or basic vLLM benchmarks) treat output tokens uniformly. With reasoning models, tokens are divided into internal reasoning tokens (`<think>` or `delta.reasoning_content`) and user-facing content tokens. Treating them identically leads to deceptive latency metrics.

`reasoning-bench` provides granular measurements:
- **TTFT (Time to First Token)**: First chunk arrival latency.
- **TTFRT (Time to First Reasoning Token)**: Latency until the model begins thinking.
- **TTFCT (Time to First Content Token)**: Crucial user-facing latency until the first actual response token is visible to the user.
- **Reasoning vs Content Token Generation TPS**: Independent generation throughput.
- **ITL (Inter-Token Latency) Distributions**: Granular p50, p90, p95, p99 tail latencies.

## Quick Start

### Installation
```bash
pip install .
```

### Run Benchmark
```bash
reasoning-bench run --endpoint http://localhost:8000/v1 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-8B --concurrency 4
```

### Sample Output
```json
{
  "suite_summary": {
    "endpoint": "http://localhost:8000/v1",
    "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-8B",
    "total_requests": 3,
    "successful_requests": 3,
    "total_duration_s": 4.12,
    "total_tokens": 1280,
    "total_reasoning_tokens": 920,
    "total_content_tokens": 360,
    "aggregate_tps": 310.68,
    "mean_ttft_ms": 42.1,
    "mean_ttfrt_ms": 42.1,
    "mean_ttfct_ms": 1820.4,
    "mean_itl_p95_ms": 18.5
  }
}
```

## Architecture
- `reasoning_bench/metrics.py`: Streaming parser handling both explicit `delta.reasoning_content` and embedded `<think>...</think>` tags with millisecond timestamp recording.
- `reasoning_bench/client.py`: High-concurrency SSE streaming benchmark client with structured summary aggregations.
- `reasoning_bench/cli.py`: Production CLI with flexible configuration and standardized JSON telemetry output.
