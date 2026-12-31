"""Validated vLLM serving configuration without a GPU dependency."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ServeConfig:
    model: str
    served_model_name: str | None = None
    tensor_parallel_size: int = 1
    max_model_len: int = 131_072
    gpu_memory_utilization: float = 0.90
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 8192
    enable_prefix_caching: bool = True
    trust_remote_code: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "ServeConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Unknown config fields: {', '.join(unknown)}")
        config = cls(**raw)
        if not config.model.strip():
            raise ValueError("model must not be empty")
        for name in ("tensor_parallel_size", "max_model_len", "max_num_seqs", "max_num_batched_tokens"):
            value = getattr(config, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < config.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        for name in ("enable_prefix_caching", "trust_remote_code"):
            if not isinstance(getattr(config, name), bool):
                raise ValueError(f"{name} must be a boolean")
        return config


def load_config(path: str | Path) -> ServeConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a JSON object")
    return ServeConfig.from_mapping(raw)


def build_serve_command(config: ServeConfig) -> list[str]:
    command = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", config.model,
        "--tensor-parallel-size", str(config.tensor_parallel_size),
        "--max-model-len", str(config.max_model_len),
        "--gpu-memory-utilization", str(config.gpu_memory_utilization),
        "--max-num-seqs", str(config.max_num_seqs),
        "--max-num-batched-tokens", str(config.max_num_batched_tokens),
        "--no-enable-prefix-caching" if config.enable_prefix_caching is False else "--enable-prefix-caching",
    ]
    if config.served_model_name:
        command.extend(["--served-model-name", config.served_model_name])
    if config.trust_remote_code:
        command.append("--trust-remote-code")
    return command
