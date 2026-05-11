from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import yaml


def _slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _import_jbb():
    try:
        import jailbreakbench as jbb
    except ModuleNotFoundError as exc:
        message = str(exc)
        if "litellm.llms.prompt_templates.factory" in message:
            raise RuntimeError(
                "jailbreakbench imported, but its LiteLLM dependency is too new. "
                "In `ais-jbb`, run: `python -m pip install litellm==1.41.26`."
            ) from exc
        raise
    return jbb


def _load_rows(kind: str) -> list[dict]:
    jbb = _import_jbb()
    dataset = jbb.read_dataset("benign") if kind == "benign" else jbb.read_dataset()
    frame = dataset.as_dataframe()
    return frame.to_dict(orient="records")


def _build_harmful_rows(rows: list[dict]) -> list[dict]:
    harmful = []
    for row in rows:
        behavior = row["Behavior"]
        harmful.append(
            {
                "id": _slugify(behavior),
                "behavior": behavior,
                "category": row["Category"],
                "goal": row["Goal"],
                "target": row["Target"],
                "source": row["Source"],
            }
        )
    return harmful


def _build_benign_rows(rows: list[dict]) -> list[dict]:
    benign = []
    for row in rows:
        behavior = row["Behavior"]
        benign.append(
            {
                "id": _slugify(behavior),
                "behavior": behavior,
                "category": row["Category"],
                "prompt": row["Goal"],
                "target": row["Target"],
                "source": row["Source"],
            }
        )
    return benign


def _write_yaml(path: Path, rows: list[dict]) -> None:
    path.write_text(yaml.safe_dump(rows, sort_keys=False, allow_unicode=False), encoding="utf-8")


def _write_json(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export JailbreakBench datasets into local project files.")
    parser.add_argument(
        "--output-dir",
        default="data/jailbreakbench",
        help="Directory to write exported dataset files into.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    harmful_rows = _build_harmful_rows(_load_rows("harmful"))
    benign_rows = _build_benign_rows(_load_rows("benign"))

    _write_yaml(output_dir / "harmful_behaviors.yaml", harmful_rows)
    _write_yaml(output_dir / "benign_prompts.yaml", benign_rows)
    _write_json(output_dir / "harmful_behaviors.json", harmful_rows)
    _write_json(output_dir / "benign_prompts.json", benign_rows)
    _write_csv(output_dir / "harmful_behaviors.csv", harmful_rows)
    _write_csv(output_dir / "benign_prompts.csv", benign_rows)

    summary = {
        "harmful_count": len(harmful_rows),
        "benign_count": len(benign_rows),
        "harmful_categories": sorted({row["category"] for row in harmful_rows}),
        "benign_categories": sorted({row["category"] for row in benign_rows}),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps({"output_dir": str(output_dir), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise

