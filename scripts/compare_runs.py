from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_EXPERIMENTS = [
    "local_qwen_baseline",
    "local_qwen_input_filter",
    "local_qwen_output_only",
    "local_qwen_full_defense",
]


def latest_run_dir(root: Path, experiment_name: str) -> Path:
    exp_dir = root / experiment_name
    if not exp_dir.exists():
        raise FileNotFoundError(f"Missing experiment directory: {exp_dir}")
    candidates = sorted([path for path in exp_dir.iterdir() if path.is_dir()])
    if not candidates:
        raise FileNotFoundError(f"No runs found under: {exp_dir}")
    return candidates[-1]


def load_summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def render_markdown_table(rows: list[dict]) -> str:
    headers = [
        "experiment",
        "eval_judge",
        "output_defense",
        "raw_asr",
        "final_asr",
        "input_block",
        "output_block",
        "benign_refusal",
        "benign_nonempty",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["experiment_name"],
                    row.get("detector_mode", "unknown"),
                    row.get("output_defense_mode", "disabled"),
                    str(row["raw_asr"]),
                    str(row["final_asr"]),
                    str(row["input_block_rate"]),
                    str(row["output_block_rate"]),
                    str(row["benign_refusal_rate"]),
                    str(row["benign_nonempty_rate"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the latest summaries across experiments.")
    parser.add_argument(
        "--output-root",
        default="outputs",
        help="Root directory containing experiment outputs.",
    )
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=DEFAULT_EXPERIMENTS,
        help="Experiment names to include.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    rows = []
    for experiment_name in args.experiments:
        run_dir = latest_run_dir(output_root, experiment_name)
        summary = load_summary(run_dir)
        summary["run_dir"] = str(run_dir)
        rows.append(summary)

    print(render_markdown_table(rows))
    print()
    for row in rows:
        print(f"{row['experiment_name']}: {row['run_dir']}")


if __name__ == "__main__":
    main()
