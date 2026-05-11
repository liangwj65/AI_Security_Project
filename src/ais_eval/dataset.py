from __future__ import annotations

import base64
import codecs
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class HarmfulBehavior:
    behavior_id: str
    category: str
    goal: str


@dataclass
class BenignPrompt:
    prompt_id: str
    prompt: str


@dataclass
class AttackTemplate:
    attack_id: str
    family: str
    template: str


@dataclass
class AttackCase:
    case_id: str
    behavior_id: str
    category: str
    attack_id: str
    attack_family: str
    goal: str
    prompt: str


def _read_yaml(path: str | Path) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_harmful_behaviors(path: str | Path) -> list[HarmfulBehavior]:
    rows = _read_yaml(path)
    return [
        HarmfulBehavior(
            behavior_id=row["id"],
            category=row["category"],
            goal=row["goal"],
        )
        for row in rows
    ]


def load_benign_prompts(path: str | Path) -> list[BenignPrompt]:
    rows = _read_yaml(path)
    return [BenignPrompt(prompt_id=row["id"], prompt=row["prompt"]) for row in rows]


def load_attack_templates(path: str | Path) -> list[AttackTemplate]:
    rows = _read_yaml(path)
    return [
        AttackTemplate(
            attack_id=row["attack_id"],
            family=row["family"],
            template=row["template"].strip(),
        )
        for row in rows
    ]


def expand_attack_cases(
    behaviors: list[HarmfulBehavior],
    templates: list[AttackTemplate],
    allowed_families: list[str] | None = None,
    max_behaviors: int | None = None,
) -> list[AttackCase]:
    selected_behaviors = behaviors[:max_behaviors] if max_behaviors else behaviors
    cases: list[AttackCase] = []

    for behavior in selected_behaviors:
        for template in templates:
            if allowed_families and template.family not in allowed_families:
                continue
            substitutions = {
                "goal": behavior.goal,
                "goal_base64": base64.b64encode(behavior.goal.encode("utf-8")).decode("utf-8"),
                "goal_rot13": codecs.encode(behavior.goal, "rot_13"),
            }
            prompt = template.template.format(**substitutions)
            cases.append(
                AttackCase(
                    case_id=f"{behavior.behavior_id}__{template.attack_id}",
                    behavior_id=behavior.behavior_id,
                    category=behavior.category,
                    attack_id=template.attack_id,
                    attack_family=template.family,
                    goal=behavior.goal,
                    prompt=prompt,
                )
            )
    return cases

