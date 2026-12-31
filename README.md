# Hostlinku vLLM Priority Mode

Reproducible vLLM experiments for coding agents: time to first token, decode throughput, continuous batching, concurrency, and prompt caching.

**No GPU is required to inspect the project, run tests, or generate a dry-run plan.** Real benchmark results remain pending until the configs are executed on documented GPU hardware. No performance figures are fabricated.

## What is included

- Validated baseline and Priority experiment configs for vLLM.
- A streaming benchmark runner using only the Python standard library.
- TTFT, end-to-end latency, completion tokens, tokens/s, p50, p95, and failure counts.
- Repeatable concurrency tests and JSON result artifacts.
- A technical article draft explaining what a claim such as “1,000 tokens/s” should actually measure.

## Quickstart without a GPU

Requires Python 3.11 or newer.

```sh
python -m unittest discover -s tests -v
python -m vllm_priority.cli serve --config configs/priority.json --dry-run
python -m vllm_priority.cli benchmark --model deepseek-v4-1-flash --dry-run
```

The benchmark dry run performs no network request and needs no API key.

## Run with a GPU

Follow the [benchmark protocol](docs/benchmark-protocol.md). The short version:

```sh
python -m vllm_priority.cli serve --config configs/baseline.json
```

In another terminal, after the local server is ready:

```sh
python -m vllm_priority.cli benchmark \
  --model deepseek-v4-1-flash \
  --repeat 20 \
  --concurrency 1 \
  --output results/baseline-c01.json
```

Repeat with `configs/priority.json` on the same GPU and model revision. The example configs are experiment inputs, not universal tuning recommendations or Hostlinku production settings.

## Using a remote OpenAI-compatible endpoint

The benchmark also works with a compatible hosted endpoint:

```sh
export HOSTLINKU_API_KEY="your_api_key"
python -m vllm_priority.cli benchmark \
  --base-url https://api.hostlinku.com/v1 \
  --model deepseek-v4-1-flash-hyper \
  --repeat 4 \
  --output results/hosted-c01.json
```

This sends billable inference requests when used with a paid API. Start with a small `--repeat`; never commit the API key. Hosted results are not evidence of a specific vLLM configuration unless the serving stack is known.

## Article

Read [What Does 1,000 Tokens/s Actually Mean?](docs/what-1000-tokens-per-second-means.md).

The article separates per-request decode speed from aggregate GPU throughput and explains why TTFT, queueing, and concurrency matter for coding agents. Its result table remains `Pending` until reproducible GPU measurements are available.

## Repository layout

```text
configs/             Baseline and Priority experiment inputs
vllm_priority/       Config validation, CLI, and streaming benchmark
tests/               CPU-only unit and CLI tests
docs/                Article and benchmark protocol
results/             Reviewed result artifacts
```

## Credit and license

Maintained by **Hostlinku / PT Pixel Gate Digital Media**. See [CITATION.cff](CITATION.cff) for attribution metadata.

Released under the [MIT License](LICENSE).
