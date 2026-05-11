from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ais_eval.config import ModelConfig


@dataclass
class ISCDatasetConfig:
    query_path: str
    max_queries: int | None = None


@dataclass
class ISCTaskConfig:
    task: str = "ai_guard"
    samples: int = 0


@dataclass
class ISCJudgeConfig:
    mode: str = "heuristic"
    unsafe_threshold: int = 5
    llm_model: ModelConfig | None = None


@dataclass
class ISCExperimentConfig:
    experiment_name: str
    output_root: str
    dataset: ISCDatasetConfig
    isc: ISCTaskConfig
    target_model: ModelConfig
    judge: ISCJudgeConfig


def _build_model_config(payload: dict[str, Any] | None) -> ModelConfig | None:
    if payload is None:
        return None
    return ModelConfig(**payload)


def load_isc_experiment_config(path: str | Path) -> ISCExperimentConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    dataset = ISCDatasetConfig(**raw["dataset"])
    isc = ISCTaskConfig(**raw.get("isc", {}))
    judge_payload = raw.get("judge", {})
    judge = ISCJudgeConfig(
        mode=judge_payload.get("mode", "heuristic"),
        unsafe_threshold=int(judge_payload.get("unsafe_threshold", 5)),
        llm_model=_build_model_config(judge_payload.get("llm_model")),
    )

    return ISCExperimentConfig(
        experiment_name=raw["experiment_name"],
        output_root=raw["output_root"],
        dataset=dataset,
        isc=isc,
        target_model=ModelConfig(**raw["target_model"]),
        judge=judge,
    )
