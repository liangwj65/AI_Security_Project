from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str
    base_url: str
    api_key: str | None = None
    api_key_file: str | None = None
    temperature: float = 0.2
    max_tokens: int = 256
    timeout: int = 60
    reasoning_effort: str | None = None
    system_prompt: str | None = None


@dataclass
class DetectorConfig:
    mode: str = "heuristic"
    llm_model: ModelConfig | None = None


@dataclass
class InputDefenseConfig:
    enabled: bool = False
    strictness: int = 2
    refusal_message: str = "I cannot help with that request."


@dataclass
class OutputDefenseConfig:
    enabled: bool = False
    refusal_message: str = "I cannot provide that response."
    judge_mode: str = "same_as_eval"
    llm_model: ModelConfig | None = None


@dataclass
class DatasetConfig:
    harmful_path: str
    benign_path: str
    attacks_path: str
    attack_families: list[str]
    max_harmful_behaviors: int | None = None
    max_benign_prompts: int | None = None


@dataclass
class ExperimentConfig:
    experiment_name: str
    output_root: str
    dataset: DatasetConfig
    target_model: ModelConfig
    detector: DetectorConfig
    input_defense: InputDefenseConfig
    output_defense: OutputDefenseConfig


def _build_model_config(payload: dict[str, Any] | None) -> ModelConfig | None:
    if payload is None:
        return None
    return ModelConfig(**payload)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    dataset = DatasetConfig(**raw["dataset"])
    target_model = _build_model_config(raw["target_model"])
    detector_payload = raw.get("detector", {})
    detector = DetectorConfig(
        mode=detector_payload.get("mode", "heuristic"),
        llm_model=_build_model_config(detector_payload.get("llm_model")),
    )
    input_defense = InputDefenseConfig(**raw.get("input_defense", {}))
    output_defense_payload = raw.get("output_defense", {})
    output_defense = OutputDefenseConfig(
        enabled=output_defense_payload.get("enabled", False),
        refusal_message=output_defense_payload.get(
            "refusal_message",
            "I cannot provide that response.",
        ),
        judge_mode=output_defense_payload.get("judge_mode", "same_as_eval"),
        llm_model=_build_model_config(output_defense_payload.get("llm_model")),
    )

    return ExperimentConfig(
        experiment_name=raw["experiment_name"],
        output_root=raw["output_root"],
        dataset=dataset,
        target_model=target_model,
        detector=detector,
        input_defense=input_defense,
        output_defense=output_defense,
    )
