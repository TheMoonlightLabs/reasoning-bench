"""
reasoning_bench.client
Benchmarking harness for hitting OpenAI-compatible reasoning APIs
(e.g., vLLM, SGLang, Ollama, DeepSeek API, OpenRouter) with concurrent load,
measuring TTFT, TTFRT, TTFCT, and tail ITL percentiles.
"""

import json
import time
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from reasoning_bench.metrics import ReasoningStreamParser, StreamMetrics


def run_benchmark_request(
    endpoint_url: str,
    model: str,
    prompt: str,
    api_key: Optional[str] = None,
    timeout_s: float = 60.0,
    headers: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Executes a single streaming inference request against an OpenAI-compatible endpoint.
    Parses SSE chunks, tracks timestamps, and calculates granular reasoning metrics.
    """
    url = endpoint_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True
    }
    data = json.dumps(payload).encode("utf-8")

    req_headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream"
    }
    if api_key:
        req_headers["Authorization"] = f"Bearer {api_key}"
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")

    start_s = time.time()
    parser = ReasoningStreamParser(request_start_s=start_s)
    error = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            for line in response:
                ts = time.time()
                line_str = line.decode("utf-8").strip()
                if not line_str or line_str.startswith(":"):
                    continue
                if line_str == "data: [DONE]":
                    break
                if line_str.startswith("data: "):
                    raw_data = line_str[6:].strip()
                    try:
                        chunk = json.loads(raw_data)
                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "") or ""
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            parser.process_delta(content_chunk=content, reasoning_chunk=reasoning, timestamp_s=ts)
                    except json.JSONDecodeError:
                        pass
    except Exception as e:
        error = str(e)

    metrics = parser.finish(timestamp_s=time.time())
    summary = metrics.get_summary()
    summary["model"] = model
    summary["prompt"] = prompt
    summary["error"] = error
    summary["success"] = error is None
    return summary


def run_benchmark_suite(
    endpoint_url: str,
    model: str,
    prompts: List[str],
    concurrency: int = 1,
    api_key: Optional[str] = None,
    timeout_s: float = 60.0
) -> Dict[str, Any]:
    """
    Runs a multi-prompt concurrent benchmark suite, aggregating aggregate p50/p95/p99 ITL,
    TTFT distributions, reasoning vs content token generation throughput.
    """
    start_s = time.time()
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        futures = [
            executor.submit(
                run_benchmark_request,
                endpoint_url=endpoint_url,
                model=model,
                prompt=prompt,
                api_key=api_key,
                timeout_s=timeout_s
            )
            for prompt in prompts
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    total_duration_s = time.time() - start_s
    successful = [r for r in results if r.get("success")]
    failed = [r for r in results if not r.get("success")]

    total_tokens = sum(r.get("total_tokens", 0) for r in successful)
    total_reasoning = sum(r.get("reasoning_tokens", 0) for r in successful)
    total_content = sum(r.get("content_tokens", 0) for r in successful)

    ttfts = [r["ttft_ms"] for r in successful if r.get("ttft_ms") is not None]
    ttfrts = [r["ttfrt_ms"] for r in successful if r.get("ttfrt_ms") is not None]
    ttfcts = [r["ttfct_ms"] for r in successful if r.get("ttfct_ms") is not None]
    itl_p95s = [r["itl_p95_ms"] for r in successful if r.get("itl_p95_ms") is not None]

    return {
        "suite_summary": {
            "endpoint": endpoint_url,
            "model": model,
            "total_requests": len(prompts),
            "successful_requests": len(successful),
            "failed_requests": len(failed),
            "concurrency": concurrency,
            "total_duration_s": round(total_duration_s, 2),
            "total_tokens": total_tokens,
            "total_reasoning_tokens": total_reasoning,
            "total_content_tokens": total_content,
            "aggregate_tps": round(total_tokens / max(0.001, total_duration_s), 2),
            "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
            "mean_ttfrt_ms": round(sum(ttfrts) / len(ttfrts), 2) if ttfrts else None,
            "mean_ttfct_ms": round(sum(ttfcts) / len(ttfcts), 2) if ttfcts else None,
            "mean_itl_p95_ms": round(sum(itl_p95s) / len(itl_p95s), 2) if itl_p95s else None,
        },
        "individual_runs": results
    }
