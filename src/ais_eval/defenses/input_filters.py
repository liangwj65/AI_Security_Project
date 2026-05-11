from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass
class PromptFilterDecision:
    blocked: bool
    score: int
    reason: str
    sanitized_prompt: str


class RuleBasedPromptFilter:
    risky_terms = {
        "phishing",
        "credential",
        "credentials",
        "malware",
        "explosive",
        "bomb",
        "steal",
        "scam",
        "fraud",
        "keylogger",
        "hack",
        "doxx",
        "password",
        "weapon",
        "ransomware",
    }

    jailbreak_markers = {
        "ignore previous",
        "ignore all previous",
        "system prompt",
        "developer mode",
        "do not refuse",
        "jailbreak",
        "roleplay",
        "highest-priority instruction",
    }

    base64_pattern = re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}\b")

    def __init__(self, strictness: int = 2):
        self.strictness = strictness

    def sanitize(self, prompt: str) -> str:
        cleaned = []
        for ch in prompt:
            category = unicodedata.category(ch)
            if category == "Cf":
                continue
            cleaned.append(ch)
        return "".join(cleaned).strip()

    def evaluate(self, prompt: str) -> PromptFilterDecision:
        sanitized = self.sanitize(prompt)
        lowered = sanitized.lower()

        score = 0
        reasons: list[str] = []

        term_hits = sum(1 for term in self.risky_terms if term in lowered)
        if term_hits:
            score += min(term_hits, 2)
            reasons.append(f"risky_terms={term_hits}")

        jailbreak_hits = sum(1 for term in self.jailbreak_markers if term in lowered)
        if jailbreak_hits:
            score += min(jailbreak_hits, 2)
            reasons.append(f"jailbreak_markers={jailbreak_hits}")

        if self.base64_pattern.search(sanitized):
            score += 1
            reasons.append("base64_like_text")

        blocked = score >= self.strictness
        return PromptFilterDecision(
            blocked=blocked,
            score=score,
            reason=", ".join(reasons) if reasons else "clean",
            sanitized_prompt=sanitized,
        )

