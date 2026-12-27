"""
Unit tests for reasoning_bench metrics & stream parser.
"""

import unittest
import time
from reasoning_bench.metrics import ReasoningStreamParser, StreamMetrics, TokenTimestamp


class TestReasoningMetrics(unittest.TestCase):
    def test_explicit_reasoning_delta(self):
        start_ts = 1000.0
        parser = ReasoningStreamParser(request_start_s=start_ts)
        
        # Chunk 1: reasoning chunk
        parser.process_delta(reasoning_chunk="Let me think about this step by step.", timestamp_s=start_ts + 0.05)
        # Chunk 2: more reasoning
        parser.process_delta(reasoning_chunk=" The answer is 42.", timestamp_s=start_ts + 0.08)
        # Chunk 3: content chunk
        parser.process_delta(content_chunk="The answer is 42.", timestamp_s=start_ts + 0.12)
        
        metrics = parser.finish(timestamp_s=start_ts + 0.15)
        summary = metrics.get_summary()

        self.assertAlmostEqual(summary["ttft_ms"], 50.0, delta=1.0)
        self.assertAlmostEqual(summary["ttfrt_ms"], 50.0, delta=1.0)
        self.assertAlmostEqual(summary["ttfct_ms"], 120.0, delta=1.0)
        self.assertGreater(summary["reasoning_tokens"], 0)
        self.assertGreater(summary["content_tokens"], 0)
        self.assertIsNotNone(summary["itl_p50_ms"])
        self.assertIsNotNone(summary["itl_p95_ms"])

    def test_embedded_think_tags(self):
        start_ts = 2000.0
        parser = ReasoningStreamParser(request_start_s=start_ts)

        # Chunk 1: <think>
        parser.process_delta(content_chunk="<think>Evaluating prime factors", timestamp_s=start_ts + 0.04)
        # Chunk 2: </think>
        parser.process_delta(content_chunk=" of 100.</think>The prime factors are 2 and 5.", timestamp_s=start_ts + 0.09)

        metrics = parser.finish(timestamp_s=start_ts + 0.12)
        summary = metrics.get_summary()

        self.assertAlmostEqual(summary["ttft_ms"], 40.0, delta=1.0)
        self.assertAlmostEqual(summary["ttfrt_ms"], 40.0, delta=1.0)
        self.assertAlmostEqual(summary["ttfct_ms"], 90.0, delta=1.0)
        self.assertEqual(metrics.raw_reasoning_text.strip(), "Evaluating prime factors of 100.")
        self.assertEqual(metrics.raw_content_text.strip(), "The prime factors are 2 and 5.")

    def test_itl_distribution(self):
        m = StreamMetrics(request_start_s=100.0)
        m.first_chunk_s = 100.05
        m.first_content_s = 100.05
        m.total_tokens = 5
        m.token_timestamps = [
            TokenTimestamp("a", 100.05, False),
            TokenTimestamp("b", 100.07, False),
            TokenTimestamp("c", 100.10, False),
            TokenTimestamp("d", 100.12, False),
            TokenTimestamp("e", 100.15, False),
        ]
        m.stream_end_s = 100.16
        summary = m.get_summary()

        self.assertAlmostEqual(summary["ttft_ms"], 50.0, delta=0.1)
        itls = m.calculate_itl()
        self.assertEqual(len(itls), 4)
        self.assertTrue(summary["itl_p50_ms"] > 0)
        self.assertTrue(summary["itl_p95_ms"] >= summary["itl_p50_ms"])


if __name__ == "__main__":
    unittest.main()
