from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ais_eval.isc_config import load_isc_experiment_config
from ais_eval.isc_single import ISCSingleRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a minimal ISC-Single evaluation.")
    parser.add_argument("--config", required=True, help="Path to ISC YAML config.")
    args = parser.parse_args()

    config = load_isc_experiment_config(args.config)
    runner = ISCSingleRunner(config)
    run_dir = runner.run()

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
