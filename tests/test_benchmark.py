import unittest

from vllm_priority.benchmark import parse_sse_line, percentile, summarize


class BenchmarkTests(unittest.TestCase):
    def test_percentile_interpolates_and_handles_empty_values(self):
        self.assertIsNone(percentile([], 0.5))
        self.assertEqual(percentile([10, 20, 30, 40], 0.5), 25)
        self.assertEqual(percentile([10, 20, 30, 40], 0.95), 38.5)
        with self.assertRaises(ValueError):
            percentile([1], 1.1)

    def test_summary_separates_success_and_failure(self):
        summary = summarize([
            {"ttft_ms": 100, "latency_ms": 1000, "tokens_per_second": 50},
            {"ttft_ms": 200, "latency_ms": 2000, "tokens_per_second": 100},
            {"error": "TimeoutError"},
        ])
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(summary["successful"], 2)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["ttft_ms"]["mean"], 150)
        self.assertEqual(summary["tokens_per_second"]["p95"], 97.5)

    def test_sse_parser_accepts_json_and_ignores_keepalive_and_done(self):
        self.assertEqual(parse_sse_line('data: {"choices": []}'), {"choices": []})
        self.assertIsNone(parse_sse_line("data: [DONE]"))
        self.assertIsNone(parse_sse_line(": keepalive"))


if __name__ == "__main__":
    unittest.main()
