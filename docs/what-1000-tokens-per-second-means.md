# What Does 1,000 Tokens/s Actually Mean?

**Author:** Hostlinku  
**Status:** Technical draft — benchmark results pending GPU execution

A four-figure tokens-per-second number sounds impressive, but it is only useful when the measurement conditions are clear. For coding agents, perceived speed depends on more than the decode rate printed on a model card.

## Per-request speed is not aggregate throughput

A single stream producing 1,000 output tokens per second and a GPU fleet producing 1,000 tokens per second across all users are different claims. This project records per-request decode rates and runs controlled concurrency experiments so the two are not conflated.

## The coding-agent latency budget

An agentic turn can include prompt processing, reasoning, tool calls, retries, and several rounds of generation. A high decode rate helps, but a slow time to first token or queued request can still dominate the user experience.

The benchmark therefore captures:

- Time to first token (TTFT)
- End-to-end request latency
- Output tokens per second
- Success and failure counts
- p50 and p95 latency across repeated requests
- Behavior as concurrency increases

## What the Priority experiment changes

The example Priority configuration increases continuous-batching limits and enables prefix caching. These are experiment inputs, not universal recommendations or a published production configuration. The correct values depend on the model, GPU memory, prompt lengths, and service-level objective.

| Configuration | TTFT p50 | Latency p95 | Output tok/s | Concurrent requests |
| --- | --- | --- | --- | --- |
| Baseline | Pending | Pending | Pending | Pending |
| Priority | Pending | Pending | Pending | Pending |

No performance number in this article should be treated as a measured result until the corresponding result artifact is committed with its hardware and software metadata.

## Why it matters

Faster decoding can make coding agents feel more responsive, shorten tool loops, and reduce the time spent waiting for retries. It does not fix a slow prompt prefill, an overloaded queue, or an inefficient agent workflow. A useful benchmark reports all of these constraints rather than cherry-picking a single number.

## Reproduce the experiment

Follow the [benchmark protocol](benchmark-protocol.md), run both configurations on the same GPU and model revision, and attach the generated JSON artifacts. Update this article only with measurements from those artifacts.

---

Maintained by **Hostlinku / PT Pixel Gate Digital Media** under the MIT License.
