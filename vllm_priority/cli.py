"""CLI for vLLM serving plans and streaming benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .benchmark import run_benchmark
from .config import build_serve_command, load_config


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="vllm-priority")
    sub = root.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Print or run a validated vLLM server command")
    serve.add_argument("--config", required=True)
    serve.add_argument("--dry-run", action="store_true")

    bench = sub.add_parser("benchmark", help="Run an OpenAI-compatible streaming benchmark")
    bench.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    bench.add_argument("--model", required=True)
    bench.add_argument("--prompt", default="Write a Python function that checks whether brackets are balanced.")
    bench.add_argument("--prompt-file")
    bench.add_argument("--repeat", type=int, default=4)
    bench.add_argument("--concurrency", type=int, default=1)
    bench.add_argument("--api-key-env", default="HOSTLINKU_API_KEY")
    bench.add_argument("--output", default="results/latest.json")
    bench.add_argument("--dry-run", action="store_true")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "serve":
            command = build_serve_command(load_config(args.config))
            if args.dry_run:
                print(json.dumps({"command": command}, indent=2))
                return 0
            return subprocess.run(command, check=False).returncode

        prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
        plan = {
            "base_url": args.base_url,
            "model": args.model,
            "prompt_chars": len(prompt),
            "repeat": args.repeat,
            "concurrency": args.concurrency,
            "api_key_env": args.api_key_env,
        }
        if args.dry_run:
            print(json.dumps({"plan": plan, "network": False}, indent=2))
            return 0
        api_key = os.environ.get(args.api_key_env)
        artifact = {"plan": plan, **run_benchmark(args.base_url, args.model, prompt, args.repeat, args.concurrency, api_key)}
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(artifact["summary"], indent=2))
        print(f"Wrote {output}")
        return 0 if artifact["summary"]["failed"] == 0 else 1
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
