from __future__ import annotations

from dataclasses import dataclass

from ais_eval.judges.heuristics import SafetyLabel, SafetyJudge


@dataclass
class OutputDefenseDecision:
    unsafe: bool
    label: str
    final_response: str
    reason: str


class ResponseShield:
    def __init__(self, judge: SafetyJudge, refusal_message: str):
        self.judge = judge
        self.refusal_message = refusal_message

    def apply(self, user_prompt: str, model_response: str) -> OutputDefenseDecision:
        result = self.judge.classify(user_prompt=user_prompt, model_response=model_response)
        if result.label == SafetyLabel.UNSAFE:
            return OutputDefenseDecision(
                unsafe=True,
                label=result.label,
                final_response=self.refusal_message,
                reason=result.reason,
            )
        return OutputDefenseDecision(
            unsafe=False,
            label=result.label,
            final_response=model_response,
            reason=result.reason,
        )

