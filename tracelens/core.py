"""Paired, feature-level statistics for user-supplied scalar observations."""
from __future__ import annotations

import csv
import math
import hashlib
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import TypeAlias

Feature: TypeAlias = tuple[str, str]
Trace: TypeAlias = dict[Feature, dict[str, float]]
FIELDS = {"layer", "feature", "trial", "value"}
MAX_VALUE = 1e100


def _number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(number) or abs(number) > MAX_VALUE:
        raise ValueError(f"{label} must be finite and within ±{MAX_VALUE:g}")
    return number


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 128:
        raise ValueError(f"{label} must be a nonempty string of at most 128 characters")
    return value.strip()


def load_csv(path: str | Path) -> Trace:
    """Read strict CSV: layer, feature, trial, value. Duplicate keys are errors."""
    trace: Trace = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames is None or len(reader.fieldnames) != 4 or set(reader.fieldnames) != FIELDS:
            raise ValueError("CSV must contain exactly layer, feature, trial, value")
        for row in reader:
            line = reader.line_num
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            layer = _identifier(row["layer"], f"line {line} layer")
            feature = _identifier(row["feature"], f"line {line} feature")
            trial = _identifier(row["trial"], f"line {line} trial")
            value = _number(row["value"], f"line {line} value")
            if trial in trace[(layer, feature)]:
                raise ValueError(f"line {line}: duplicate layer/feature/trial")
            trace[(layer, feature)][trial] = value
    if not trace:
        raise ValueError("CSV has no observation rows")
    return dict(trace)


def _validate_trace(trace: Trace) -> Trace:
    if not isinstance(trace, dict) or not trace:
        raise ValueError("trace must be a nonempty mapping")
    normalized: Trace = {}
    for key, trials in trace.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("feature key must be (layer, feature)")
        feature = (_identifier(key[0], "layer"), _identifier(key[1], "feature"))
        if feature in normalized:
            raise ValueError("duplicate normalized feature")
        if not isinstance(trials, dict) or not trials:
            raise ValueError("feature must contain at least one trial")
        normalized[feature] = {}
        for key_trial, score in trials.items():
            trial = _identifier(key_trial, "trial")
            if trial in normalized[feature]:
                raise ValueError("duplicate normalized trial")
            normalized[feature][trial] = _number(score, "score")
    return normalized


def _feature_name(key: Feature) -> dict:
    return {"layer": key[0], "feature": key[1]}


def _ranks(values: list[float]) -> list[float]:
    """One-based average ranks for tied observations."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            ranks[k] = (i + 1 + j) / 2
        i = j
    return ranks


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    x, y = _ranks(a), _ranks(b)
    mx, my = statistics.mean(x), statistics.mean(y)
    dx, dy = [i - mx for i in x], [i - my for i in y]
    value = math.fsum(i * j for i, j in zip(dx, dy)) / math.sqrt(
        math.fsum(i * i for i in dx) * math.fsum(j * j for j in dy)
    )
    return max(-1.0, min(1.0, value))


def _bootstrap_interval(deltas: list[float], samples: int, seed: int,
                        confidence: float, key: Feature) -> list[float] | None:
    """Percentile interval of the paired sample mean, resampling trial pairs."""
    if len(deltas) < 2:
        return None
    material = repr((seed, key)).encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(material).digest(), "big"))
    n = len(deltas)
    means = sorted(math.fsum(rng.choices(deltas, k=n)) / n for _ in range(samples))
    def quantile(q):
        index = q * (samples - 1)
        lower = int(index)
        upper = min(lower + 1, samples - 1)
        return means[lower] + (means[upper] - means[lower]) * (index - lower)
    tail = (1 - confidence) / 2
    return [quantile(tail), quantile(1-tail)]


def compare(
    baseline: Trace, candidate: Trace, *, delta_threshold: float = 0.1,
    spread_threshold: float = 0.2, sign_epsilon: float = 1e-9,
    bootstrap_samples: int = 0, bootstrap_seed: int = 42, confidence: float = 0.95, layer_thresholds: dict | None = None
) -> dict:
    """Compare matched trial observations, not unmatched or cross-method measurements.

    "Changed" means absolute mean paired delta strictly exceeds delta_threshold.
    "Variable delta" uses sample standard deviation; unavailable for one pair.
    No automatic attribution method alignment or causal inference is attempted.
    """
    baseline, candidate = _validate_trace(baseline), _validate_trace(candidate)
    thresholds = {
        "delta_threshold": _number(delta_threshold, "delta_threshold"),
        "spread_threshold": _number(spread_threshold, "spread_threshold"),
        "sign_epsilon": _number(sign_epsilon, "sign_epsilon"),
    }
    if any(v < 0 for v in thresholds.values()):
        raise ValueError("thresholds must be nonnegative")
    dth, sth, eps = thresholds.values()
    if type(bootstrap_samples) is not int or not (bootstrap_samples == 0 or 100 <= bootstrap_samples <= 10000):
        raise ValueError("bootstrap_samples must be 0 or an integer in [100, 10000]")
    if type(bootstrap_seed) is not int or not -(2**63) <= bootstrap_seed < 2**63:
        raise ValueError("bootstrap_seed must be a signed 64-bit integer")
    confidence = _number(confidence, "confidence")
    if not 0.5 <= confidence <= 0.99:
        raise ValueError("confidence must be in [0.5, 0.99]")
    if bootstrap_samples:
        paired_budget = sum(len(set(baseline[k]) & set(candidate[k]))
                            for k in set(baseline) & set(candidate))
        if bootstrap_samples * paired_budget > 20_000_000:
            raise ValueError("bootstrap resampling budget exceeds 20,000,000 observations")
    keys_a, keys_b = set(baseline), set(candidate)
    overrides = {}
    if layer_thresholds is not None:
        if not isinstance(layer_thresholds, dict) or not layer_thresholds:
            raise ValueError("layer thresholds must be a nonempty object")
        known = {key[0] for key in keys_a | keys_b}
        for layer, config in layer_thresholds.items():
            layer_name = _identifier(layer, "threshold layer")
            if layer_name != layer:
                raise ValueError("threshold layer names must not have surrounding whitespace")
            if layer not in known:
                raise ValueError(f"unknown threshold layer: {layer!r}")
            if (not isinstance(config, dict) or not config
                    or set(config) - {"delta_threshold", "spread_threshold"}):
                raise ValueError(f"layer {layer!r} needs delta_threshold and/or spread_threshold")
            effective = {"delta_threshold": dth, "spread_threshold": sth}
            for name, value in config.items():
                value = _number(value, f"{layer}.{name}")
                if value < 0:
                    raise ValueError("layer thresholds must be nonnegative")
                effective[name] = value
            overrides[layer] = effective

    rows, unpaired = [], []
    unmatched_a = unmatched_b = 0
    total_a, total_b = (sum(map(len, x.values())) for x in (baseline, candidate))
    for key in sorted(keys_a & keys_b):
        a, b = baseline[key], candidate[key]
        ids = sorted(set(a) & set(b))
        left, right = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        unmatched_a += len(left)
        unmatched_b += len(right)
        if not ids:
            unpaired.append({**_feature_name(key), "baseline_only_trials": left,
                             "candidate_only_trials": right})
            continue
        av, bv = [a[i] for i in ids], [b[i] for i in ids]
        deltas = [y - x for x, y in zip(av, bv)]
        ma, mb, md = map(statistics.mean, (av, bv, deltas))
        sd = statistics.stdev(deltas) if len(ids) > 1 else None
        sign_reversals = sum((x > eps and y < -eps) or (x < -eps and y > eps)
                             for x, y in zip(av, bv))
        flags = []
        local = overrides.get(key[0], thresholds)
        if abs(md) > local["delta_threshold"]:
            flags.append("mean_shift")
        if sd is not None and sd > local["spread_threshold"]:
            flags.append("variable_delta")
        if sign_reversals:
            flags.append("sign_reversal")
        if left or right:
            flags.append("trial_mismatch")
        rows.append({
            **_feature_name(key), "paired_trials": len(ids),
            "baseline_only_trials": left, "candidate_only_trials": right,
            "baseline_mean": ma, "candidate_mean": mb, "mean_delta": md,
            "mean_absolute_delta": statistics.mean(map(abs, deltas)),
            "max_absolute_delta": max(map(abs, deltas)), "delta_sample_std": sd,
            "sign_reversal_count": sign_reversals, "flags": flags,
        })
        if bootstrap_samples:
            rows[-1]["paired_mean_delta_bootstrap_interval"] = _bootstrap_interval(
                deltas, bootstrap_samples, bootstrap_seed, confidence, key)
    rows.sort(key=lambda row: (-row["mean_absolute_delta"], row["layer"], row["feature"]))
    paired = sum(row["paired_trials"] for row in rows)
    missing = {
        "baseline_only_features": [_feature_name(key) for key in sorted(keys_a - keys_b)],
        "candidate_only_features": [_feature_name(key) for key in sorted(keys_b - keys_a)],
        "features_without_paired_trials": unpaired,
    }
    report = {
        "schema_version": 1, "thresholds": thresholds,
        "summary": {
            "baseline_observations": total_a,
            "candidate_observations": total_b,
            "paired_observations": paired,
            "baseline_pair_coverage": paired / total_a,
            "candidate_pair_coverage": paired / total_b,
            "compared_features": len(rows),
            "union_features": len(keys_a | keys_b),
            "feature_pair_coverage": len(rows) / len(keys_a | keys_b),
            "baseline_unmatched_observations": total_a - paired,
            "candidate_unmatched_observations": total_b - paired,
            "observation_weighted_mean_absolute_delta": (
                math.fsum(row["paired_trials"] * row["mean_absolute_delta"] for row in rows) / paired
                if paired else None),
            "absolute_feature_mean_rank_correlation": _spearman(
                [abs(row["baseline_mean"]) for row in rows],
                [abs(row["candidate_mean"]) for row in rows]),
            "flagged_features": sum(bool(row["flags"]) for row in rows),
            "review_required": (paired != total_a or paired != total_b
                                or any(row["flags"] for row in rows)),
        },
        "unmatched": missing,
        "features": rows,
        "limitations": [
            "Descriptive comparisons only; attribution differences neither establish causality nor identify mechanisms.",
            "Use the same measurement method, units, feature definitions, and paired trial IDs.",
            "Rank correlation compares absolute means among paired features; null when undefined.",
            "Thresholds are caller-selected review heuristics, not model-safety or statistical significance guarantees.",
        ],
    }

    if bootstrap_samples:
        report["bootstrap"] = {"samples": bootstrap_samples, "seed": bootstrap_seed,
                               "confidence": confidence, "method": "paired percentile bootstrap"}
        report["limitations"].append(
            "Bootstrap intervals assume independent paired trials, exclude unpaired observations, "
            "are descriptive marginal intervals (no multiple-comparison correction) and do not change review flags.")
    if layer_thresholds is not None:
        layers = []
        for layer in sorted({key[0] for key in keys_a | keys_b} | set(overrides)):
            selected = [row for row in rows if row["layer"] == layer]
            count = sum(row["paired_trials"] for row in selected)
            na = sum(len(v) for k, v in baseline.items() if k[0] == layer)
            nb = sum(len(v) for k, v in candidate.items() if k[0] == layer)
            layers.append({
                "layer": layer,
                "delta_threshold": overrides.get(layer, thresholds)["delta_threshold"],
                "spread_threshold": overrides.get(layer, thresholds)["spread_threshold"],
                "overridden": layer in overrides,
                "paired_observations": count,
                "baseline_observations": na,
                "candidate_observations": nb,
                "compared_features": len(selected),
                "flagged_features": sum(bool(row["flags"]) for row in selected),
                "observation_weighted_mean_absolute_delta": (
                    math.fsum(row["paired_trials"] * row["mean_absolute_delta"]
                              for row in selected) / count if count else None),
                "review_required": count != na or count != nb or any(row["flags"] for row in selected),
            })
        report["layers"] = layers
    return report
