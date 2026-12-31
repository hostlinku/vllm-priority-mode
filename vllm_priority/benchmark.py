"""Small OpenAI-compatible streaming benchmark using the Python standard library."""

from __future__ import annotations

import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def parse_sse_line(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    data = json.loads(payload)
    return data if isinstance(data, dict) else None


def stream_chat(base_url: str, model: str, prompt: str, api_key: str | None = None, timeout: int = 120) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.perf_counter()
    ttft_ms = None
    output_chunks: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            chunk = parse_sse_line(raw_line.decode("utf-8", errors="replace"))
            if not chunk:
                continue
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                content = choice.get("delta", {}).get("content")
                if content:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000
                    output_chunks.append(content)
    latency_ms = (time.perf_counter() - started) * 1000
    completion_tokens = usage.get("completion_tokens")
    estimated = completion_tokens is None
    if estimated:
        completion_tokens = len(output_chunks)
    return {
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "latency_ms": round(latency_ms, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion_tokens,
        "completion_tokens_estimated": estimated,
        "tokens_per_second": round(completion_tokens / (latency_ms / 1000), 3) if latency_ms > 0 else None,
        "output_chars": len("".join(output_chunks)),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in results if not row.get("error")]
    summary: dict[str, Any] = {"requests": len(results), "successful": len(successful), "failed": len(results) - len(successful)}
    for metric in ("ttft_ms", "latency_ms", "tokens_per_second"):
        values = [float(row[metric]) for row in successful if row.get(metric) is not None]
        summary[metric] = {
            "p50": round(percentile(values, 0.50), 3) if values else None,
            "p95": round(percentile(values, 0.95), 3) if values else None,
            "mean": round(sum(values) / len(values), 3) if values else None,
        }
    return summary


def run_benchmark(base_url: str, model: str, prompt: str, repeat: int, concurrency: int, api_key: str | None = None) -> dict[str, Any]:
    if repeat <= 0 or concurrency <= 0:
        raise ValueError("repeat and concurrency must be positive integers")

    def run_one(index: int) -> dict[str, Any]:
        try:
            return {"request": index, **stream_chat(base_url, model, prompt, api_key)}
        except Exception as error:  # Preserve per-request failures in the result artifact.
            return {"request": index, "error": type(error).__name__}

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(run_one, range(1, repeat + 1)))
    return {"results": results, "summary": summarize(results)}
