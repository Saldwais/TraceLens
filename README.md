# TraceLens

[![TraceLens project showcase and documented evidence](docs/marketing/project-evidence.jpg)](https://github.com/Saldwais/TraceLens/blob/main/validation/rice-grain-case-study.md)

**[Explore the documented evidence](https://github.com/Saldwais/TraceLens/blob/main/validation/rice-grain-case-study.md)** · [View original project artwork](docs/marketing/project-cover.jpg)

**Inspect what changed between two sets of model interpretation observations.**
TraceLens is a small offline Python tool for paired comparison of user-supplied
feature attributions or activation-ablation observations. It helps reviewers
identify changes worth investigating rather than claiming to decode a model.

## Quick start

Python 3.10+; no runtime dependencies, network requests, API keys or model downloads.

```sh
git clone https://github.com/Saldwais/TraceLens.git
cd TraceLens
python -m tracelens examples/baseline.csv examples/candidate.csv
python -m unittest discover -s tests -v
```

Optional local installation: `python -m pip install .`. The `tracelens`
command then provides the same arguments.

## Input and output

CSV fields (exactly these four, in any order):

| Field | Meaning |
| --- | --- |
| layer | stable label of layer or group |
| feature | stable feature identifier within layer |
| trial | paired observation ID (same input, prompt/rendering, or controlled condition) |
| value | finite signed scalar attribution or measured ablation effect |

Compare **only** equivalent methods, units, baselines, aggregation and feature
definitions. Do not compare anonymous neuron indices between unrelated models
without independently establishing correspondence. Trial labels must be unique
within each layer/feature; duplicate observations, nonfinite values and malformed
rows are rejected. Whitespace around labels is stripped. Absolute values above
1e100 are rejected to avoid arithmetic overflow.

Output is JSON, including:

- paired observation/feature coverage and unmatched counts, with explicit lists of absent features/trials;
- signed mean change, mean and maximum absolute change, sign reversals (excluding values within epsilon);
- sample standard deviation of paired differences (null for a single pair);
- ranking by mean absolute paired change and Spearman correlation between absolute feature means (ties receive average ranks; null for no meaningful ranks);
- threshold-based flags for mean shifts, variable deltas, sign reversals or unmatched trials.

Thresholds are strict greater-than comparisons for mean shift and spread. A trial
is paired only on identical layer, feature and trial labels. Missing observations
are never treated as zero. Overall MAE weights each paired observation equally.
Partial or disjoint inputs remain valid, but set `review_required`; metrics
without sufficient paired data are null.

```sh
python -m tracelens examples/baseline.csv examples/candidate.csv \
  --delta-threshold 0.1 --spread-threshold 0.2 --sign-epsilon 0.001 \
  --output report.json
```

`--output` creates a new file and refuses to overwrite. By default reports go to
stdout, exit 0 on valid input. `--fail-on-change` makes the command exit 1 when
review is required, useful for a regression gate; invalid input or IO errors exit 2.

## Reproducible synthetic demo

The examples are invented traces, **not** measured neural activations. They
represent nine observations per file, with seven paired observations over four
features (77.8% paired observation coverage in each file). Shape has a -0.225
mean shift, context has a sign reversal and high variation, and position is
partially paired. Legacy/new features are absent on opposite sides. Review is
required. Run the command directly to reproduce these results.

## Library use

```python
from tracelens import compare, load_csv
report = compare(load_csv("examples/baseline.csv"),
                 load_csv("examples/candidate.csv"))
assert report["summary"]["review_required"]
```

## Optional paired uncertainty interval

Use `--bootstrap-samples 1000 --bootstrap-seed 42 --confidence 0.95` to add a
seeded percentile bootstrap interval for the **mean paired difference** per
feature. Trial pairs, not separate baseline/candidate values, are resampled.
A single matched trial has no interval (null); unmatched trials are excluded.
The optional analysis is bounded to 100–10,000 resamples and 20 million total
paired resampling operations; 0 (default) keeps the previous schema/behavior.
Intervals assume independent trials and describe sampling variability, not
causal effects, multiple-comparison-adjusted inference, model stochasticity,
or deployment safety. They never override existing review flags.

## Scientific and operational limits

TraceLens receives supplied numbers; it does not access proprietary model
internals, run attribution algorithms, validate the labels or understand prompts.
Attributions or observed ablation effects are method-dependent; correlations and
differences are descriptive, **not causal explanations**. Thresholds are not
calibrated safety guarantees or significance tests. The sample data cannot
validate real model interpretability. Real evaluation requires documented
methods, independently verified alignment and held-out examples.

MIT licensed. Maintained by Saleh Aldwais.

## Layer-specific thresholds

Layers can operate on different numeric scales. Pass a JSON file to override either threshold for selected layers and include a per-layer summary:

```sh
python -m tracelens examples/baseline.csv examples/candidate.csv --layer-thresholds layers.json --fail-on-change
```

Example `layers.json`: `{"layer1": {"delta_threshold": 0.5, "spread_threshold": 1.0}}`. Use layer names present in your input. Either threshold may be omitted to inherit the global value. Unknown layers are rejected. Sign reversals and missing observations still require review. Without this option, the existing report is unchanged.

## Latest verification

On December 30, 2026, `python3 -m unittest discover -s tests -v`: **43/43 tests passed**. See [verification results](validation/2026-12-30-development.md). Comparisons describe supplied scalar data and do not establish causality. No model was run.
