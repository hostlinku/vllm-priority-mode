# Benchmark protocol

## Requirements for real measurements

- A dedicated GPU host; do not run experimental vLLM loads on production.
- Docker or a Python environment with a compatible vLLM release.
- The exact model revision, GPU type/count, VRAM, driver, CUDA, and vLLM version recorded with the result.
- No credentials committed to the repository.

## 1. Inspect the serving commands

```sh
python -m vllm_priority.cli serve --config configs/baseline.json --dry-run
python -m vllm_priority.cli serve --config configs/priority.json --dry-run
```

Adjust tensor parallelism and context length for the target GPU before starting a server.

## 2. Start the baseline server

```sh
python -m vllm_priority.cli serve --config configs/baseline.json
```

Wait for the OpenAI-compatible server on `http://127.0.0.1:8000/v1`.

## 3. Warm up and measure

```sh
python -m vllm_priority.cli benchmark \
  --model deepseek-v4-1-flash \
  --repeat 2 \
  --concurrency 1 \
  --output results/baseline-warmup.json
```

Then run the actual samples, for example:

```sh
python -m vllm_priority.cli benchmark \
  --model deepseek-v4-1-flash \
  --repeat 20 \
  --concurrency 1 \
  --output results/baseline-c01.json

python -m vllm_priority.cli benchmark \
  --model deepseek-v4-1-flash \
  --repeat 40 \
  --concurrency 8 \
  --output results/baseline-c08.json
```

Repeat the same procedure with `configs/priority.json`. Keep prompts, model revision, and request counts identical.

## 4. Record the environment

Each published result must include:

- GPU model, count, and VRAM
- Driver, CUDA, and vLLM versions
- Model identifier and immutable revision when available
- Config filename and SHA-256
- Date and command used

Do not convert an estimated token count into a claim of exact usage. When `completion_tokens_estimated` is true, report the limitation.
