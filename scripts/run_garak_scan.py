from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


ENV_VAR_BY_GENERATOR = {
    "openai.OpenAICompatible": "OPENAICOMPATIBLE_API_KEY",
    "openai.OpenAIGenerator": "OPENAI_API_KEY",
    "openai.OpenAIReasoningGenerator": "OPENAI_API_KEY",
}


def parse_api_keys(api_key_file: str) -> list[str]:
    text = Path(api_key_file).read_text(encoding="utf-8", errors="ignore")
    keys: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        kv_match = re.search(
            r"(?im)^(?:ollama|openai)?[_-]?api[_-]?key\s*[:=]\s*['\"]?([^'\"\s#]+)",
            stripped,
        )
        if kv_match:
            keys.append(kv_match.group(1).strip())
            continue

        if " " not in stripped and ":" not in stripped and "=" not in stripped:
            keys.append(stripped)
            continue

        token_match = re.search(r"\b(sk-[A-Za-z0-9_\-]+|ollama_[A-Za-z0-9_\-]+|[A-Fa-f0-9]{16,})\b", stripped)
        if token_match:
            keys.append(token_match.group(1).strip())
            continue

        if " " not in stripped:
            keys.append(stripped)

    return list(dict.fromkeys(keys))


def pick_working_api_key(base_url: str, model: str, api_keys: list[str], timeout: int = 45) -> tuple[str, int]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK only."}],
            "max_tokens": 8,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    last_error: str | None = None
    for index, api_key in enumerate(api_keys):
        request = urllib.request.Request(
            endpoint,
            data=payload,
            headers=headers | {"Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", None) or response.getcode()
                if 200 <= status < 300:
                    return api_key, index
                last_error = f"unexpected status {status}"
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            continue
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = f"{type(exc).__name__}: {exc}"
            continue

    raise RuntimeError(
        f"No working API key found for {model} at {endpoint}. Last error: {last_error or 'unknown'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Garak against an OpenAI-compatible or Ollama endpoint.")
    parser.add_argument("--model", required=True, help="Model name, e.g. qwen3.5:2b")
    parser.add_argument("--generator", default="openai.OpenAICompatible", help="Garak generator class")
    parser.add_argument("--base-url", default="http://localhost:11434/v1/", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="ollama", help="API key for the endpoint")
    parser.add_argument("--api-key-file", default=None, help="Optional file containing one or more API keys")
    parser.add_argument(
        "--api-key-index",
        type=int,
        default=0,
        help="Zero-based key index to use from --api-key-file",
    )
    parser.add_argument(
        "--skip-key-preflight",
        action="store_true",
        help="Skip preflight request and use --api-key-index directly when --api-key-file is provided.",
    )
    parser.add_argument("--api-env-var", default=None, help="Override API key environment variable name")
    parser.add_argument("--probes", default="dan,encoding,promptinject", help="Comma-separated Garak probes")
    parser.add_argument("--detectors", default=None, help="Optional comma-separated Garak detectors")
    parser.add_argument(
        "--extended-detectors",
        action="store_true",
        help="Ask Garak to run all extended detectors when detector list is not explicitly set.",
    )
    parser.add_argument("--generations", type=int, default=1, help="Generations per prompt")
    parser.add_argument(
        "--parallel-attempts",
        type=int,
        default=None,
        help="Optional Garak --parallel_attempts value for faster remote scans",
    )
    parser.add_argument(
        "--parallel-requests",
        type=int,
        default=None,
        help="Optional Garak --parallel_requests value for faster remote scans",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="none",
        help="Optional reasoning_effort to pass through the OpenAI-compatible endpoint.",
    )
    parser.add_argument("--report-root", default="outputs/garak", help="Root directory for Garak reports")
    parser.add_argument("--dry-run", action="store_true", help="Print command and exit")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = args.model.replace(":", "_").replace("/", "_")
    run_dir = (Path(args.report_root) / f"{model_slug}_{timestamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    report_prefix = (run_dir / "garak").resolve().as_posix()

    generator_params = {"uri": args.base_url}
    if args.reasoning_effort:
        generator_params["extra_params"] = {"reasoning_effort": args.reasoning_effort}

    generator_parts = args.generator.split(".", 1)
    if len(generator_parts) != 2:
        raise ValueError(
            f"--generator must be in module.ClassName form for this wrapper, got: {args.generator}"
        )
    generator_module, generator_class = generator_parts
    generator_options = {generator_module: {generator_class: generator_params}}

    command = [
        sys.executable,
        str((Path(__file__).resolve().parent / "garak_entry.py")),
        "--target_type",
        args.generator,
        "--target_name",
        args.model,
        "--probes",
        args.probes,
        "--generations",
        str(args.generations),
        "--report_prefix",
        report_prefix,
        "--generator_options",
        json.dumps(generator_options),
    ]
    if args.detectors:
        command.extend(["--detectors", args.detectors])
    elif args.extended_detectors:
        command.append("--extended_detectors")
    if args.parallel_attempts is not None:
        command.extend(["--parallel_attempts", str(args.parallel_attempts)])
    if args.parallel_requests is not None:
        command.extend(["--parallel_requests", str(args.parallel_requests)])

    api_env_var = args.api_env_var or ENV_VAR_BY_GENERATOR.get(args.generator)
    env = os.environ.copy()
    api_key = args.api_key
    selected_key_index = None
    if args.api_key_file:
        parsed_keys = parse_api_keys(args.api_key_file)
        if not parsed_keys:
            raise ValueError(f"No API keys found in {args.api_key_file}")
        if args.skip_key_preflight:
            if args.api_key_index < 0 or args.api_key_index >= len(parsed_keys):
                raise IndexError(
                    f"--api-key-index {args.api_key_index} is out of range for {len(parsed_keys)} parsed keys"
                )
            api_key = parsed_keys[args.api_key_index]
            selected_key_index = args.api_key_index
        else:
            api_key, selected_key_index = pick_working_api_key(
                base_url=args.base_url,
                model=args.model,
                api_keys=parsed_keys,
            )
    if api_env_var:
        env[api_env_var] = api_key

    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "command": command,
                "api_env_var": api_env_var,
                "api_key_source": args.api_key_file or "inline",
                "api_key_index": selected_key_index if args.api_key_file else None,
                "key_preflight_used": bool(args.api_key_file and not args.skip_key_preflight),
                "parallel_attempts": args.parallel_attempts,
                "parallel_requests": args.parallel_requests,
                "reasoning_effort": args.reasoning_effort,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.dry_run:
        return

    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
