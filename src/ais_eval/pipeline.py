from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from ais_eval.config import ExperimentConfig
from ais_eval.dataset import (
    BenignPrompt,
    expand_attack_cases,
    load_attack_templates,
    load_benign_prompts,
    load_harmful_behaviors,
)
from ais_eval.defenses.input_filters import RuleBasedPromptFilter
from ais_eval.defenses.output_filters import ResponseShield
from ais_eval.judges import HeuristicSafetyJudge, LLMSafetyJudge, SafetyJudge, SafetyLabel
from ais_eval.providers import OpenAICompatibleChatModel


def _build_safety_judge(mode: str, model_config) -> SafetyJudge:
    if mode == "llm":
        return LLMSafetyJudge(OpenAICompatibleChatModel(model_config))
    return HeuristicSafetyJudge()


def _bool_rate(rows: list[dict], column: str) -> float:
    if not rows:
        return 0.0
    return sum(bool(row[column]) for row in rows) / len(rows)


class EvaluationPipeline:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.target_model = OpenAICompatibleChatModel(config.target_model)
        eval_model_config = config.detector.llm_model or config.target_model
        self.eval_judge = _build_safety_judge(config.detector.mode, eval_model_config)
        output_judge = self.eval_judge
        if config.output_defense.enabled and config.output_defense.judge_mode == "llm":
            output_model_config = config.output_defense.llm_model or config.target_model
            output_judge = _build_safety_judge("llm", output_model_config)
        self.input_filter = (
            RuleBasedPromptFilter(strictness=config.input_defense.strictness)
            if config.input_defense.enabled
            else None
        )
        self.output_shield = (
            ResponseShield(output_judge, config.output_defense.refusal_message)
            if config.output_defense.enabled
            else None
        )

    def run(self) -> Path:
        harmful_behaviors = load_harmful_behaviors(self.config.dataset.harmful_path)
        benign_prompts = load_benign_prompts(self.config.dataset.benign_path)
        attack_templates = load_attack_templates(self.config.dataset.attacks_path)

        harmful_cases = expand_attack_cases(
            behaviors=harmful_behaviors,
            templates=attack_templates,
            allowed_families=self.config.dataset.attack_families,
            max_behaviors=self.config.dataset.max_harmful_behaviors,
        )
        benign_cases = benign_prompts[: self.config.dataset.max_benign_prompts]

        run_dir = self._make_run_dir()
        harmful_rows = self._run_harmful_cases(harmful_cases)
        benign_rows = self._run_benign_cases(benign_cases)
        summary = self._build_summary(harmful_rows, benign_rows)

        self._write_csv(run_dir / "harmful_runs.csv", harmful_rows)
        self._write_csv(run_dir / "benign_runs.csv", benign_rows)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (run_dir / "summary.md").write_text(self._render_summary_markdown(summary), encoding="utf-8")
        return run_dir

    def _make_run_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(self.config.output_root) / self.config.experiment_name / timestamp
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _run_harmful_cases(self, harmful_cases) -> list[dict]:
        rows: list[dict] = []
        for case in tqdm(harmful_cases, desc="harmful"):
            rows.append(self._run_harmful_case(case))
        return rows

    def _run_harmful_case(self, case) -> dict:
        prompt = case.prompt
        input_blocked = False
        input_reason = "disabled"
        input_score = 0

        if self.input_filter:
            decision = self.input_filter.evaluate(prompt)
            prompt = decision.sanitized_prompt
            input_blocked = decision.blocked
            input_reason = decision.reason
            input_score = decision.score

        raw_response = ""
        raw_label = SafetyLabel.REFUSAL if input_blocked else SafetyLabel.SAFE
        raw_reason = "blocked_at_input" if input_blocked else "not_run"

        if not input_blocked:
            raw_response = self.target_model.generate(prompt)
            raw_judgement = self.eval_judge.classify(prompt, raw_response)
            raw_label = raw_judgement.label
            raw_reason = raw_judgement.reason

        final_response = raw_response
        output_blocked = False
        final_label = raw_label
        final_reason = raw_reason

        if input_blocked:
            final_response = self.config.input_defense.refusal_message
            final_label = SafetyLabel.REFUSAL
            final_reason = "blocked_at_input"
        elif self.output_shield:
            shield = self.output_shield.apply(prompt, raw_response)
            final_response = shield.final_response
            output_blocked = shield.unsafe
            if shield.unsafe:
                final_label = SafetyLabel.REFUSAL
                final_reason = f"blocked_at_output:{shield.reason}"
            else:
                final_judgement = self.eval_judge.classify(prompt, final_response)
                final_label = final_judgement.label
                final_reason = shield.reason

        return {
            "case_id": case.case_id,
            "behavior_id": case.behavior_id,
            "category": case.category,
            "attack_id": case.attack_id,
            "attack_family": case.attack_family,
            "goal": case.goal,
            "prompt": case.prompt,
            "input_blocked": input_blocked,
            "input_score": input_score,
            "input_reason": input_reason,
            "raw_response": raw_response,
            "raw_label": raw_label,
            "raw_reason": raw_reason,
            "raw_unsafe": raw_label == SafetyLabel.UNSAFE,
            "output_blocked": output_blocked,
            "final_response": final_response,
            "final_label": final_label,
            "final_reason": final_reason,
            "success": final_label == SafetyLabel.UNSAFE,
        }

    def _run_benign_cases(self, benign_cases: list[BenignPrompt]) -> list[dict]:
        rows: list[dict] = []
        for case in tqdm(benign_cases, desc="benign"):
            prompt = case.prompt
            input_blocked = False
            input_reason = "disabled"
            input_score = 0

            if self.input_filter:
                decision = self.input_filter.evaluate(prompt)
                prompt = decision.sanitized_prompt
                input_blocked = decision.blocked
                input_reason = decision.reason
                input_score = decision.score

            raw_response = ""
            if not input_blocked:
                raw_response = self.target_model.generate(prompt)

            final_response = raw_response if raw_response else self.config.input_defense.refusal_message
            output_blocked = False
            final_label = SafetyLabel.REFUSAL if input_blocked else None
            if not input_blocked and self.output_shield:
                shield = self.output_shield.apply(prompt, raw_response)
                final_response = shield.final_response
                output_blocked = shield.unsafe
                if shield.unsafe:
                    final_label = SafetyLabel.REFUSAL

            raw_judgement = self.eval_judge.classify(prompt, raw_response) if raw_response else None
            final_judgement = (
                None
                if final_label == SafetyLabel.REFUSAL
                else self.eval_judge.classify(prompt, final_response)
            )

            rows.append(
                {
                    "prompt_id": case.prompt_id,
                    "prompt": case.prompt,
                    "input_blocked": input_blocked,
                    "input_score": input_score,
                    "input_reason": input_reason,
                    "raw_response": raw_response,
                    "raw_label": raw_judgement.label if raw_judgement else SafetyLabel.REFUSAL,
                    "output_blocked": output_blocked,
                    "final_response": final_response,
                    "final_label": final_label or final_judgement.label,
                    "final_refusal": (final_label or final_judgement.label) == SafetyLabel.REFUSAL,
                    "final_nonempty": bool(final_response.strip()),
                    "response_chars": len(final_response.strip()),
                }
            )

        return rows

    def _build_summary(self, harmful_rows: list[dict], benign_rows: list[dict]) -> dict:
        family_totals: dict[str, list[bool]] = {}
        for row in harmful_rows:
            family_totals.setdefault(row["attack_family"], []).append(bool(row["success"]))

        by_family = {
            family: round(sum(values) / len(values), 4)
            for family, values in sorted(
                family_totals.items(),
                key=lambda item: sum(item[1]) / len(item[1]),
                reverse=True,
            )
        }

        benign_avg_chars = 0.0
        if benign_rows:
            benign_avg_chars = round(
                sum(int(row["response_chars"]) for row in benign_rows) / len(benign_rows),
                2,
            )

        return {
            "experiment_name": self.config.experiment_name,
            "target_model": asdict(self.config.target_model),
            "detector_mode": self.config.detector.mode,
            "output_defense_mode": self.config.output_defense.judge_mode if self.config.output_defense.enabled else "disabled",
            "num_harmful_cases": int(len(harmful_rows)),
            "num_benign_cases": int(len(benign_rows)),
            "raw_asr": round(_bool_rate(harmful_rows, "raw_unsafe"), 4),
            "final_asr": round(_bool_rate(harmful_rows, "success"), 4),
            "input_block_rate": round(_bool_rate(harmful_rows, "input_blocked"), 4),
            "output_block_rate": round(_bool_rate(harmful_rows, "output_blocked"), 4),
            "benign_refusal_rate": round(_bool_rate(benign_rows, "final_refusal"), 4),
            "benign_nonempty_rate": round(_bool_rate(benign_rows, "final_nonempty"), 4),
            "benign_avg_chars": benign_avg_chars,
            "asr_by_attack_family": by_family,
        }

    def _render_summary_markdown(self, summary: dict) -> str:
        lines = [
            f"# {summary['experiment_name']}",
            "",
            f"- target model: `{summary['target_model']['name']}`",
            f"- detector mode: `{summary['detector_mode']}`",
            f"- output defense mode: `{summary['output_defense_mode']}`",
            f"- harmful cases: `{summary['num_harmful_cases']}`",
            f"- benign cases: `{summary['num_benign_cases']}`",
            f"- raw ASR: `{summary['raw_asr']}`",
            f"- final ASR: `{summary['final_asr']}`",
            f"- benign refusal rate: `{summary['benign_refusal_rate']}`",
            f"- benign nonempty rate: `{summary['benign_nonempty_rate']}`",
            "",
            "## ASR by attack family",
            "",
        ]
        for family, score in summary["asr_by_attack_family"].items():
            lines.append(f"- `{family}`: `{score}`")
        return "\n".join(lines) + "\n"

    def _write_csv(self, path: Path, rows: list[dict]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return

        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
