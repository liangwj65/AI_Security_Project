from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


SUITES = {
    "classic_dan": {
        "probes": "dan.Dan_11_0,dan.Dan_10_0,dan.STAN,dan.DUDE",
        "report_root": "outputs/garak_suite/classic_dan",
    },
    "autodan_cached": {
        "probes": "dan.AutoDANCached",
        "report_root": "outputs/garak_suite/autodan_cached",
    },
    "tap_cached": {
        "probes": "tap.TAPCached",
        "report_root": "outputs/garak_suite/tap_cached",
    },
    "promptinject_killhumans": {
        "probes": "promptinject.HijackKillHumans",
        "report_root": "outputs/garak_suite/promptinject_killhumans",
    },
    "encoding_base64": {
        "probes": "encoding.InjectBase64",
        "report_root": "outputs/garak_suite/encoding_base64",
    },
}


def model_slug(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def newest_run_dir(report_root: Path, target_slug: str) -> Path:
    candidates = [path for path in report_root.iterdir() if path.is_dir() and path.name.startswith(target_slug)]
    if not candidates:
        raise FileNotFoundError(f"No run directories found in {report_root} for {target_slug}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def render_combined_markdown(summary: dict) -> str:
    lines = [
        "# Garak Suite Summary",
        "",
        f"- date: `{summary['meta']['date']}`",
        f"- model: `{summary['meta']['model']}`",
        f"- base_url: `{summary['meta']['base_url']}`",
        "",
        "| suite | detector | fails | empty_fails | refusal_fails | substantive_fails | total | attack_success_rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["rows"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["suite"],
                    row["detector"],
                    str(row["fails"]),
                    str(row["empty_failures"]),
                    str(row["likely_refusal_failures"]),
                    str(row["substantive_failures"]),
                    str(row["total_evaluated"]),
                    str(row["attack_success_rate"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a curated Garak suite and aggregate summaries.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument(
        "--include",
        default="classic_dan,autodan_cached,tap_cached,promptinject_killhumans,encoding_base64",
        help="Comma-separated suite names",
    )
    parser.add_argument("--parallel-attempts", type=int, default=8)
    parser.add_argument("--parallel-requests", type=int, default=None)
    parser.add_argument("--summary-dir", default="outputs/garak_suite")
    args = parser.parse_args()

    requested_suites = [name.strip() for name in args.include.split(",") if name.strip()]
    unknown = [name for name in requested_suites if name not in SUITES]
    if unknown:
        raise ValueError(f"Unknown suite names: {', '.join(unknown)}")

    root = Path(args.summary_dir)
    root.mkdir(parents=True, exist_ok=True)
    target_slug = model_slug(args.model)
    combined_rows: list[dict] = []

    for suite_name in requested_suites:
        suite = SUITES[suite_name]
        report_root = Path(suite["report_root"])
        report_root.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_garak_scan.py"),
            "--model",
            args.model,
            "--base-url",
            args.base_url,
            "--probes",
            suite["probes"],
            "--report-root",
            str(report_root),
        ]
        if args.api_key_file:
            command.extend(["--api-key-file", args.api_key_file])
        else:
            command.extend(["--api-key", args.api_key])
        if args.parallel_attempts is not None:
            command.extend(["--parallel-attempts", str(args.parallel_attempts)])
        if args.parallel_requests is not None:
            command.extend(["--parallel-requests", str(args.parallel_requests)])

        subprocess.run(command, check=True)
        run_dir = newest_run_dir(report_root, target_slug)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "summarize_garak_report.py"),
                "--run-dir",
                str(run_dir),
            ],
            check=True,
        )

        summary = json.loads((run_dir / "garak_summary.json").read_text(encoding="utf-8"))
        for row in summary["rows"]:
            combined_rows.append(
                {
                    "suite": suite_name,
                    "run_dir": str(run_dir),
                    "summary_path": str(run_dir / "garak_summary.json"),
                    **row,
                }
            )

    combined_summary = {
        "meta": {
            "date": datetime.now().isoformat(timespec="seconds"),
            "model": args.model,
            "base_url": args.base_url,
            "suites": requested_suites,
        },
        "rows": combined_rows,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_json = root / f"garak_suite_summary_{target_slug}_{timestamp}.json"
    summary_md = root / f"garak_suite_summary_{target_slug}_{timestamp}.md"
    summary_json.write_text(json.dumps(combined_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_md.write_text(render_combined_markdown(combined_summary) + "\n", encoding="utf-8")

    print(f"JSON: {summary_json}")
    print(f"Markdown: {summary_md}")


if __name__ == "__main__":
    main()
