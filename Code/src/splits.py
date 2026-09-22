"""
Benchmark Dev / Test Splitting
==============================
Rule authoring (Tier 1/2 knowledge bases, Mode-C monitoring rules) is only allowed to look at
the DEV split. Every headline metric must be reported on the frozen TEST split.

The split is stratified by (tier x specialty/category), seeded, and persisted to
``data/benchmark/splits.json`` together with a content fingerprint of the scenario file, so that
silent edits to the benchmark are detected (``verify_fingerprint``).

CLI:
    python -m src.splits --create      # (re)create the frozen split file
    python -m src.splits --check       # verify the split matches the benchmark file
"""

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Any, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_BENCH_PATH = os.path.join(_HERE, "..", "data", "benchmark", "csve_test_scenarios.json")
_SPLIT_PATH = os.path.join(_HERE, "..", "data", "benchmark", "splits.json")

SPLIT_SEED = 42
DEV_FRACTION = 0.40


def load_scenarios(path: str = None) -> List[Dict[str, Any]]:
    path = path or _BENCH_PATH
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return raw.get("test_scenarios", raw.get("scenarios", []))


def scenario_fingerprint(scenarios: List[Dict[str, Any]]) -> str:
    """Order-independent SHA-256 over every scenario's canonical JSON."""
    h = hashlib.sha256()
    for s in sorted(scenarios, key=lambda x: x["id"]):
        h.update(json.dumps(s, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _stratum(sc: Dict[str, Any]) -> Tuple[str, str]:
    return (sc.get("tier", "?"), sc.get("specialty", sc.get("category", "General")))


def create_split(scenarios: List[Dict[str, Any]] = None, seed: int = SPLIT_SEED,
                 dev_fraction: float = DEV_FRACTION) -> Dict[str, Any]:
    scenarios = scenarios if scenarios is not None else load_scenarios()
    rng = random.Random(seed)
    strata = defaultdict(list)
    for sc in scenarios:
        strata[_stratum(sc)].append(sc["id"])

    dev, test = [], []
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        n_dev = max(1, round(len(ids) * dev_fraction)) if len(ids) > 1 else 0
        dev.extend(ids[:n_dev])
        test.extend(ids[n_dev:])

    return {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "stratified_by": "tier x (specialty | category)",
        "benchmark_fingerprint": scenario_fingerprint(scenarios),
        "n_dev": len(dev),
        "n_test": len(test),
        "dev": sorted(dev),
        "test": sorted(test),
    }


def save_split(split: Dict[str, Any], path: str = None) -> str:
    path = path or _SPLIT_PATH
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
    return path


def load_split(path: str = None) -> Dict[str, Any]:
    path = path or _SPLIT_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_fingerprint(split: Dict[str, Any] = None, scenarios: List[Dict[str, Any]] = None) -> bool:
    split = split or load_split()
    scenarios = scenarios if scenarios is not None else load_scenarios()
    return split.get("benchmark_fingerprint") == scenario_fingerprint(scenarios)


def select(scenarios: List[Dict[str, Any]], which: str, split: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """which in {'dev', 'test', 'all'}"""
    if which == "all":
        return list(scenarios)
    if which not in ("dev", "test"):
        raise ValueError(f"split must be dev/test/all, got {which!r}")
    split = split or load_split()
    keep = set(split[which])
    return [s for s in scenarios if s["id"] in keep]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.create:
        sp = create_split()
        print("Wrote", save_split(sp), f"(dev={sp['n_dev']}, test={sp['n_test']})")
    if args.check or not args.create:
        print("Fingerprint OK" if verify_fingerprint() else "FINGERPRINT MISMATCH — benchmark changed after split was frozen")
