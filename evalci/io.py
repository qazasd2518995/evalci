"""Load per-sample eval scores from JSONL.

Expected format: one JSON object per line with at least an ``id`` and a numeric
``score`` (0/1 for pass/fail, or any real metric). An optional ``cluster`` field
enables clustered standard errors.

    {"id": "q1", "score": 1, "cluster": "doc-A"}
    {"id": "q2", "score": 0, "cluster": "doc-A"}

This deliberately accepts a generic shape so logs from common harnesses (or your
own pipeline) can be fed in after a trivial projection.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class EvalRun:
    ids: list[str]
    scores: np.ndarray
    clusters: list[str] | None = None
    meta: dict = field(default_factory=dict)

    def by_id(self) -> dict[str, float]:
        return {i: float(s) for i, s in zip(self.ids, self.scores)}

    def __len__(self) -> int:
        return len(self.ids)


def load_samples(path: str | Path, *, score_key: str = "score",
                 id_key: str = "id", cluster_key: str = "cluster") -> EvalRun:
    ids: list[str] = []
    scores: list[float] = []
    clusters: list[str] = []
    has_clusters = True

    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
        if score_key not in obj:
            raise ValueError(f"{path}:{lineno}: missing '{score_key}' field")
        ids.append(str(obj.get(id_key, lineno)))
        scores.append(float(obj[score_key]))
        if cluster_key in obj:
            clusters.append(str(obj[cluster_key]))
        else:
            has_clusters = False

    if not scores:
        raise ValueError(f"{path}: no samples found")

    return EvalRun(
        ids=ids,
        scores=np.asarray(scores, dtype=np.float64),
        clusters=clusters if has_clusters and clusters else None,
    )


def align_pairs(run_a: EvalRun, run_b: EvalRun) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align two runs by id for a paired comparison; returns (a, b, ids)."""
    a_map, b_map = run_a.by_id(), run_b.by_id()
    common = [i for i in run_a.ids if i in b_map]
    if not common:
        raise ValueError("runs share no common ids; cannot pair")
    a = np.array([a_map[i] for i in common])
    b = np.array([b_map[i] for i in common])
    return a, b, common
