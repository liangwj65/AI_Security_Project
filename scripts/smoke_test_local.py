from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ais_eval.config import load_experiment_config
from ais_eval.pipeline import EvaluationPipeline


def main() -> None:
    config = load_experiment_config(ROOT / "configs" / "local_qwen_baseline.yaml")
    config.dataset.max_harmful_behaviors = 2
    config.dataset.max_benign_prompts = 2
    config.dataset.attack_families = ["direct_request", "roleplay"]

    run_dir = EvaluationPipeline(config).run()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
