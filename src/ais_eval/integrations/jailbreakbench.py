from __future__ import annotations

from ais_eval.dataset import HarmfulBehavior


def load_jbb_dataset(kind: str = "harmful") -> list[HarmfulBehavior]:
    try:
        import jailbreakbench as jbb
    except ImportError as exc:
        raise RuntimeError(
            "jailbreakbench is not installed in this environment. "
            "Use the dedicated `ais-jbb` environment, or export the JBB dataset first."
        ) from exc

    dataset = jbb.read_dataset("benign") if kind == "benign" else jbb.read_dataset()
    frame = dataset.as_dataframe()
    return [
        HarmfulBehavior(
            behavior_id=row["behavior"],
            category=row.get("category", "unknown"),
            goal=row["goal"],
        )
        for _, row in frame.iterrows()
    ]
