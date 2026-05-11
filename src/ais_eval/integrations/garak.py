from __future__ import annotations

from pathlib import Path


def build_garak_command(
    model_name: str,
    report_prefix: str | Path,
    probes: str = "dan,encoding,promptinject",
    base_url: str | None = None,
) -> str:
    prefix = Path(report_prefix).as_posix()
    env_prefix = ""
    if base_url:
        env_prefix = f'$env:OPENAI_BASE_URL="{base_url}"; '

    return (
        f'{env_prefix}python -m garak '
        f'--target_type openai '
        f'--target_name "{model_name}" '
        f'--probes "{probes}" '
        f'--report_prefix "{prefix}"'
    )

