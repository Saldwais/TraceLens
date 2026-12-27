# Independent chemical-feature holdout and paired uncertainty validation

Executed December 27, 2026 UTC. This enhances the prior [digit-image ablation experiment](uci-digits-ablation.md) with a different **real measured** domain and a new optional paired percentile bootstrap interval. It validates the TraceLens comparison implementation, not model causal internals.

- Source: [UCI Wine chemical analysis data](https://doi.org/10.24432/C5PC7J), 178 samples, 13 features, three labels, distributed by scikit-learn `load_wine`. No raw data redistributed. Concatenated little-endian float64 features plus little-endian int64 labels SHA-256: `3a28849ef2366c4b9d4e382b3fa5624a66f693c04d7fdcf43c529bbb0bb338d7`.
- CPU; Python 3.12, sklearn 1.8.0, NumPy 2.3.5. Three predetermined stratified split seeds (17,29,43), each 124 training and 54 held-out samples; test samples may overlap between splits. Standard-scaled logistic regression and random forest (100 trees, one CPU worker) trained on each split, without test labels in fitting.
- Each held-out sample yields 13 paired observations: signed reduction in predicted true-class probability after one feature replaced with that split's pooled training-only median. Both models use the same trial ID, feature, group, input and replacement reference. These are measurable perturbation effects, not causal explanations.
- Diagnostic delta threshold 0.02, spread 0.1, default epsilon; 1,000 paired percentile resamples per feature, fixed seed 42, marginal 95% intervals. Bootstrap intervals assume independent paired trials within a feature, exclude unmatched trials and lack multiple-comparison adjustment. They do not change review flags.

## Actual CLI observations

| Split seed | Model accuracy Logistic / RF | Matched pairs | Flagged features | Mean absolute paired delta | Absolute mean rank correlation | Marginal intervals excluding 0 |
|---|---|---:|---:|---:|---:|---:|
| 17 | 100% / 100% | 702 | 13 | 0.044033 | 0.56044 | 6 |
| 29 | 98.15% / 96.30% | 702 | 12 | 0.041577 | 0.69231 | 7 |
| 43 | 96.30% / 96.30% | 702 | 13 | 0.049293 | 0.23626 | 9 |

2,106 paired **split-observation** pairs total, not unique observations or independent model runs in a statistical meta-analysis. All actual model comparisons flagged review (exit 1). An identical real-trace control for each split gave zero flagged features, all intervals [0,0] and exit 0. Three separate controls deleting one candidate row maintained candidate pairing coverage 100% but reduced baseline coverage, correctly exiting 1. Independently computed NumPy means match reported per-feature paired means. Interval endpoints were checked to be ordered and within the sampled observed-delta range. The 39 local unit/CLI tests passed (29 original + 10 focused regressions).

Even perfect held-out classification accuracy in seed 17 did not imply agreement on feature-ablation effects; numerical differences demonstrate why review can be important. No claim that the bootstrap intervals are valid for dependent samples or LLM outputs, or that flagged features are harmful.

## Reproduce

From this repository checkout, Python and free scikit-learn/numpy are the only optional dependencies for the experiment. TraceLens itself remains dependency-free.

```sh
python -m pip install scikit-learn==1.8.0 numpy==2.3.5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validation/wine-bootstrap.py
python -m unittest discover -s tests -v
```

The [actual tested harness](wine-bootstrap.py) runs the CLI, independently checks means and controls, and deletes temporary CSVs on completion. Floating point and model outputs may vary with dependency/platform version. No API or paid compute.
