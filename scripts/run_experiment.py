from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description="Run jailbreak robustness evaluation.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    pipeline = EvaluationPipeline(config)
    run_dir = pipeline.run()

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

