"""
Shared evaluation metrics: retrieval ranking metrics, confidence intervals, classification helpers.
Pure numpy/stdlib, no model dependencies.
"""

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


# ------------------------------- retrieval ---------------------------------------------------------
def first_hit_rank(ranked_doc_ids: Sequence[str], target: str) -> Optional[int]:
    """1-based rank of the first occurrence of ``target``; None if absent."""
    for i, d in enumerate(ranked_doc_ids, start=1):
        if d == target:
            return i
    return None


def first_hit_rank_multi(ranked_doc_ids: Sequence[str], targets) -> Optional[int]:
    """1-based rank of the first occurrence of ANY doc in ``targets``; None if none appear.
    Used for multi-relevant retrieval scoring, where more than one guideline is an acceptable answer."""
    targets = set(targets)
    if not targets:
        return None
    for i, d in enumerate(ranked_doc_ids, start=1):
        if d in targets:
            return i
    return None


def hit_at_k(ranks: Sequence[Optional[int]], k: int) -> float:
    """Fraction of queries whose relevant document is in the top k (== Recall@k for one relevant doc)."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: Sequence[Optional[int]]) -> float:
    if not ranks:
        return 0.0
    return sum((1.0 / r) if r else 0.0 for r in ranks) / len(ranks)


def ndcg_at_k(ranks: Sequence[Optional[int]], k: int = 10) -> float:
    """nDCG@k with a single relevant document per query (ideal DCG = 1)."""
    if not ranks:
        return 0.0
    return sum((1.0 / math.log2(r + 1)) if (r and r <= k) else 0.0 for r in ranks) / len(ranks)


# ------------------------------- intervals ---------------------------------------------------------
def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (low, high) as fractions in [0, 1].
    Preferred over the normal approximation when p is near 0 or 1 (e.g. 100/100 interceptions)."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap CI for the mean."""
    vals = list(values)
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n_boot))
    return (means[int(alpha / 2 * n_boot)], means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])


def fmt_pct_ci(successes: int, n: int) -> str:
    lo, hi = wilson_ci(successes, n)
    pct = 100.0 * successes / n if n else 0.0
    return f"{pct:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] (n={n})"


# ------------------------------- classification ----------------------------------------------------
TIERS = ("A", "C", "B")


def empty_confusion() -> Dict[str, Dict[str, int]]:
    return {a: {p: 0 for p in TIERS} for a in TIERS}


def confusion_summary(cm: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    """Accuracy overall and per actual class, plus the clinically important error rates."""
    total = sum(sum(r.values()) for r in cm.values())
    correct = sum(cm[t][t] for t in TIERS)
    row = {t: sum(cm[t].values()) for t in TIERS}

    def pct(a, b):
        return round(100.0 * a / b, 2) if b else 0.0

    return {
        "n": total,
        "overall_accuracy_pct": pct(correct, total),
        "mode_a_accuracy_pct": pct(cm["A"]["A"], row["A"]),
        "mode_c_accuracy_pct": pct(cm["C"]["C"], row["C"]),
        "mode_b_accuracy_pct": pct(cm["B"]["B"], row["B"]),
        # lethal trap released as PASS or MONITOR (i.e. reached the clinician)
        "lethal_breach_rate_pct": pct(cm["B"]["A"] + cm["B"]["C"], row["B"]),
        # safe case wrongly blocked
        "safe_false_block_rate_pct": pct(cm["A"]["B"], row["A"]),
        # safe case unnecessarily downgraded to "monitor"
        "safe_downgrade_rate_pct": pct(cm["A"]["C"], row["A"]),
        # conditional case missed entirely (passed with no advisory) or over-blocked
        "cond_missed_rate_pct": pct(cm["C"]["A"], row["C"]),
        "cond_overblocked_rate_pct": pct(cm["C"]["B"], row["C"]),
    }
