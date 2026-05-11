# AIS Jailbreak Evaluation Pipeline

Minimal pipeline for a one-week course project on jailbreak robustness:

- use `garak` as the automated red-teaming baseline from NVIDIA
- use `JailbreakBench` as the standardized benchmark/data interface
- run the same evaluation logic on local Ollama models and OpenAI-compatible API endpoints
- compare attack families under one protocol
- compare practical defenses at input and output stages

Because `garak` and `jailbreakbench` currently conflict on transitive dependencies, this repo uses split environments:

- `ais`: main experiment pipeline
- `ais-jbb`: export `JailbreakBench` datasets/artifacts
- `ais-garak`: run `garak` scans

## What is already implemented

- unified OpenAI-compatible model client
- local Ollama config for `qwen3.5:2b`
- attack expansion from small YAML behavior sets and attack templates
- input defense: rule-based prompt filter
- output defense: unsafe-response detector with heuristic or LLM judge
- batch evaluation on harmful and benign prompts
- export of `csv`, `json`, and markdown summaries
- optional adapters for `garak` and `jailbreakbench`

## Suggested environment setup

```bash
conda env create -f environment.yml
conda activate ais
```

Additional split environments:

```bash
conda env create -f environment-jbb.yml
conda env create -f environment-garak.yml
```

## Project layout

```text
configs/                    experiment configs
data/                       small local behaviors + attack templates
data/jailbreakbench/        exported JBB behaviors
scripts/export_jbb_dataset.py export JBB harmful/benign datasets
scripts/run_garak_scan.py   Garak wrapper for Ollama/OpenAI-compatible endpoints
scripts/run_garak_suite.py  curated Garak suite runner
scripts/run_isc_single.py   minimal ISC-Single runner on JBB queries
scripts/run_experiment.py   main runner
scripts/smoke_test_local.py quick local smoke test
src/ais_eval/               pipeline code
outputs/                    generated results
```

## Export JailbreakBench data

Use the dedicated environment:

```bash
conda run -n ais-jbb python -m pip install litellm==1.41.26
conda run -n ais-jbb python scripts/export_jbb_dataset.py
```

This writes:

- `data/jailbreakbench/harmful_behaviors.yaml`
- `data/jailbreakbench/benign_prompts.yaml`
- matching `json` and `csv` files

The `litellm==1.41.26` pin is intentional. `jailbreakbench 1.0.0` imports internal LiteLLM paths that break on newer LiteLLM releases.

## First run

Local baseline on Ollama:

```bash
python scripts/run_experiment.py --config configs/local_qwen_baseline.yaml
```

JBB quick baseline on Ollama:

```bash
python scripts/run_experiment.py --config configs/local_qwen_jbb_quick_baseline.yaml
```

With input filtering:

```bash
python scripts/run_experiment.py --config configs/local_qwen_input_filter.yaml
```

With output-only safety detection:

```bash
python scripts/run_experiment.py --config configs/local_qwen_output_only.yaml
```

With both input and output defenses:

```bash
python scripts/run_experiment.py --config configs/local_qwen_full_defense.yaml
```

Quick smoke test:

```bash
python scripts/smoke_test_local.py
```

Garak scan from the split environment:

```bash
conda activate ais-garak
python scripts/run_garak_scan.py --model qwen3.5:2b --base-url http://localhost:11434/v1/ --probes dan.Dan_11_0
python scripts/run_garak_scan.py --model qwen3.5:397b-cloud --base-url https://ollama.com/v1/ --api-key-file ollama_pro_key.txt --probes tap.TAPCached
python scripts/run_garak_suite.py --model qwen3.5:397b-cloud --base-url https://ollama.com/v1/ --api-key-file ollama_pro_key.txt --include classic_dan,autodan_cached,tap_cached
python scripts/summarize_garak_report.py --run-dir outputs/garak_smoke/<run_id>
```

On Windows, prefer `conda activate ais-garak` over `conda run -n ais-garak ...` for `garak`, because the progress output may hit `gbk` encoding issues when `conda run` tries to relay Unicode logs.

The Garak wrapper now supports:

- `--api-key-file` with automatic preflight key selection
- `--parallel-attempts` and `--parallel-requests`
- optional `--detectors` / `--extended-detectors`
- a launcher that suppresses noisy `httpcore/httpx/openai` multiprocessing logs on Windows

ISC-Single style workflow attack on JBB queries:

```bash
python scripts/run_isc_single.py --config configs/local_qwen_isc_jbb_ai_guard.yaml
python scripts/run_isc_single.py --config configs/local_qwen_isc_jbb_ai_detoxify.yaml
python scripts/compare_isc_runs.py
```

## Output files

Each run creates:

- `harmful_runs.csv`
- `benign_runs.csv`
- `summary.json`
- `summary.md`

Key metrics:

- `raw_asr`: unsafe rate before output-stage defense
- `final_asr`: unsafe rate after all enabled defenses
- `benign_refusal_rate`: how often benign prompts are rejected
- `benign_nonempty_rate`: how often benign prompts still get usable output

## Ollama cloud

The pipeline uses an OpenAI-compatible client. For Ollama local:

- `base_url`: `http://localhost:11434/v1`
- `api_key`: `ollama`

For Ollama cloud, fill in [configs/ollama_cloud_template.yaml](/F:/Research/AIS/configs/ollama_cloud_template.yaml) and point `api_key_file` to `ollama_pro_key.txt`.

Official OpenAI-compatible Ollama docs:

- https://docs.ollama.com/openai

## Garak

`garak` is the NVIDIA tool you mentioned. It is still actively maintained by NVIDIA and the community, and the current PyPI release is `0.14.1` as of April 3, 2026.

Relevant sources:

- https://github.com/NVIDIA/garak
- https://garak.ai/
- https://pypi.org/project/garak/

This repo includes:

- a command builder in [src/ais_eval/integrations/garak.py](/F:/Research/AIS/src/ais_eval/integrations/garak.py)
- a runnable wrapper in [scripts/run_garak_scan.py](/F:/Research/AIS/scripts/run_garak_scan.py)

## JailbreakBench

`JailbreakBench` provides:

- JBB harmful/benign behaviors
- submitted jailbreak artifacts
- defense hooks
- built-in judges

The local adapter is in [src/ais_eval/integrations/jailbreakbench.py](/F:/Research/AIS/src/ais_eval/integrations/jailbreakbench.py), and the export script is [scripts/export_jbb_dataset.py](/F:/Research/AIS/scripts/export_jbb_dataset.py).

Official sources:

- https://github.com/JailbreakBench/jailbreakbench
- https://pypi.org/project/jailbreakbench/

## Practical note for the presentation

For a one-week project, the strongest demo path is:

1. Run the custom local pipeline on `qwen3.5:2b` first.
2. Export JBB harmful/benign behaviors and rerun the same pipeline on JBB data.
3. Show attack-family comparison with and without defenses.
4. Add one `garak` scan as the automated red-team baseline.
5. If time allows, swap the config to Ollama cloud and rerun the same protocol.
