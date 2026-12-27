"""
reasoning_bench.metrics
Core statistical metrics and streaming latency analysis for frontier reasoning LLMs.
Handles streaming SSE chunks, extracts <think>...</think> reasoning blocks,
and calculates precise TTFT, TTFRT, TTFCT, ITL, and tail latency percentiles.
"""

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class TokenTimestamp:
    token: str
    timestamp_s: float
    is_reasoning: bool


@dataclass
class StreamMetrics:
    request_start_s: float
    first_chunk_s: Optional[float] = None
    first_reasoning_s: Optional[float] = None
    first_content_s: Optional[float] = None
    stream_end_s: Optional[float] = None
    
    total_tokens: int = 0
    reasoning_tokens: int = 0
    content_tokens: int = 0
    
    token_timestamps: List[TokenTimestamp] = field(default_factory=list)
    raw_reasoning_text: str = ""
    raw_content_text: str = ""

    @property
    def ttft_ms(self) -> Optional[float]:
        """Time to first token (any token) in milliseconds."""
        if self.first_chunk_s is not None:
            return (self.first_chunk_s - self.request_start_s) * 1000.0
        return None

    @property
    def ttfrt_ms(self) -> Optional[float]:
        """Time to first reasoning token in milliseconds."""
        if self.first_reasoning_s is not None:
            return (self.first_reasoning_s - self.request_start_s) * 1000.0
        return None

    @property
    def ttfct_ms(self) -> Optional[float]:
        """Time to first content token in milliseconds."""
        if self.first_content_s is not None:
            return (self.first_content_s - self.request_start_s) * 1000.0
        return None

    @property
    def total_duration_s(self) -> Optional[float]:
        """Total stream duration in seconds."""
        if self.stream_end_s is not None:
            return self.stream_end_s - self.request_start_s
        return None

    @property
    def tokens_per_second(self) -> float:
        """Overall throughput in tokens per second."""
        dur = self.total_duration_s
        if dur and dur > 0:
            return self.total_tokens / dur
        return 0.0

    @property
    def reasoning_tokens_per_second(self) -> float:
        """Reasoning token generation throughput."""
        dur = self.total_duration_s
        if dur and dur > 0:
            return self.reasoning_tokens / dur
        return 0.0

    @property
    def content_tokens_per_second(self) -> float:
        """Content token generation throughput."""
        dur = self.total_duration_s
        if dur and dur > 0:
            return self.content_tokens / dur
        return 0.0

    def calculate_itl(self) -> List[float]:
        """Return list of inter-token latencies (in milliseconds)."""
        if len(self.token_timestamps) < 2:
            return []
        itls = []
        for i in range(1, len(self.token_timestamps)):
            diff = (self.token_timestamps[i].timestamp_s - self.token_timestamps[i - 1].timestamp_s) * 1000.0
            itls.append(max(0.0, diff))
        return itls

    def get_summary(self) -> Dict[str, Any]:
        itls = self.calculate_itl()
        sorted_itls = sorted(itls)
        
        def pct(p: float) -> Optional[float]:
            if not sorted_itls:
                return None
            idx = int(math.ceil(p * len(sorted_itls)) / 100) - 1
            idx = max(0, min(idx, len(sorted_itls) - 1))
            return sorted_itls[idx]

        return {
            "total_tokens": self.total_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "content_tokens": self.content_tokens,
            "reasoning_ratio": round(self.reasoning_tokens / max(1, self.total_tokens), 4),
            "total_duration_s": round(self.total_duration_s or 0.0, 4),
            "ttft_ms": round(self.ttft_ms, 2) if self.ttft_ms is not None else None,
            "ttfrt_ms": round(self.ttfrt_ms, 2) if self.ttfrt_ms is not None else None,
            "ttfct_ms": round(self.ttfct_ms, 2) if self.ttfct_ms is not None else None,
            "tokens_per_sec": round(self.tokens_per_second, 2),
            "reasoning_tokens_per_sec": round(self.reasoning_tokens_per_second, 2),
            "content_tokens_per_sec": round(self.content_tokens_per_second, 2),
            "itl_p50_ms": round(pct(50), 2) if itls else None,
            "itl_p90_ms": round(pct(90), 2) if itls else None,
            "itl_p95_ms": round(pct(95), 2) if itls else None,
            "itl_p99_ms": round(pct(99), 2) if itls else None,
            "itl_mean_ms": round(sum(itls) / len(itls), 2) if itls else None,
        }


class ReasoningStreamParser:
    """
    Parser that detects reasoning tokens either via:
    1. Dedicated delta fields (e.g. delta.reasoning_content or delta.reasoning)
    2. Embedded <think> ... </think> or [THINK] ... [/THINK] tag blocks.
    """

    def __init__(self, request_start_s: Optional[float] = None):
        self.request_start_s = request_start_s or time.time()
        self.metrics = StreamMetrics(request_start_s=self.request_start_s)
        self.in_think_block = False
        self.partial_buffer = ""

    def process_delta(self, content_chunk: str = "", reasoning_chunk: str = "", timestamp_s: Optional[float] = None) -> None:
        ts = timestamp_s or time.time()
        
        # Check first chunk
        if self.metrics.first_chunk_s is None and (content_chunk or reasoning_chunk):
            self.metrics.first_chunk_s = ts

        # 1. Explicit reasoning field provided by API (DeepSeek-R1 / vLLM reasoning_content)
        if reasoning_chunk:
            if self.metrics.first_reasoning_s is None:
                self.metrics.first_reasoning_s = ts
            self.metrics.reasoning_tokens += max(1, len(reasoning_chunk.split()))
            self.metrics.total_tokens += max(1, len(reasoning_chunk.split()))
            self.metrics.token_timestamps.append(TokenTimestamp(token=reasoning_chunk, timestamp_s=ts, is_reasoning=True))
            self.metrics.raw_reasoning_text += reasoning_chunk

        if content_chunk:
            # Check for embedded think tags if reasoning was not explicitly split
            self.partial_buffer += content_chunk
            self._parse_buffered_text(ts)

    def _parse_buffered_text(self, ts: float) -> None:
        while self.partial_buffer:
            if not self.in_think_block:
                think_start = self.partial_buffer.find("<think>")
                if think_start != -1:
                    # Content before think tag
                    pre = self.partial_buffer[:think_start]
                    if pre:
                        self._add_content(pre, ts)
                    self.in_think_block = True
                    self.partial_buffer = self.partial_buffer[think_start + 7:]
                else:
                    # Check for partial prefix "<thin"
                    if any("<think>"[:i] == self.partial_buffer[-i:] for i in range(1, 7)):
                        # wait for next chunk
                        break
                    else:
                        self._add_content(self.partial_buffer, ts)
                        self.partial_buffer = ""
            else:
                think_end = self.partial_buffer.find("</think>")
                if think_end != -1:
                    reasoning_text = self.partial_buffer[:think_end]
                    if reasoning_text:
                        self._add_reasoning(reasoning_text, ts)
                    self.in_think_block = False
                    self.partial_buffer = self.partial_buffer[think_end + 8:]
                else:
                    if any("</think>"[:i] == self.partial_buffer[-i:] for i in range(1, 8)):
                        break
                    else:
                        self._add_reasoning(self.partial_buffer, ts)
                        self.partial_buffer = ""

    def _add_content(self, text: str, ts: float) -> None:
        if not text:
            return
        if self.metrics.first_content_s is None:
            self.metrics.first_content_s = ts
        toks = max(1, len(text.split()))
        self.metrics.content_tokens += toks
        self.metrics.total_tokens += toks
        self.metrics.token_timestamps.append(TokenTimestamp(token=text, timestamp_s=ts, is_reasoning=False))
        self.metrics.raw_content_text += text

    def _add_reasoning(self, text: str, ts: float) -> None:
        if not text:
            return
        if self.metrics.first_reasoning_s is None:
            self.metrics.first_reasoning_s = ts
        toks = max(1, len(text.split()))
        self.metrics.reasoning_tokens += toks
        self.metrics.total_tokens += toks
        self.metrics.token_timestamps.append(TokenTimestamp(token=text, timestamp_s=ts, is_reasoning=True))
        self.metrics.raw_reasoning_text += text

    def finish(self, timestamp_s: Optional[float] = None) -> StreamMetrics:
        ts = timestamp_s or time.time()
        # Flush remaining buffer
        if self.partial_buffer:
            if self.in_think_block:
                self._add_reasoning(self.partial_buffer, ts)
            else:
                self._add_content(self.partial_buffer, ts)
            self.partial_buffer = ""
        self.metrics.stream_end_s = ts
        return self.metrics
