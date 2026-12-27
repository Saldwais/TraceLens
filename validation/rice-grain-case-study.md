# Real rice-grain classification: paired feature-perturbation comparison

TraceLens compares measured model effects; it does not extract model explanations itself. Here we trained two actual CPU classifiers on the same independent training data and compared their output sensitivity using consistently defined median replacement on the same held-out grains. The predeclared review gate was mean shift >0.10, spread >0.20 or sign reversal outside epsilon 0.001, with 700 paired bootstrap resamples (seed 42).

## Measured results

- 7 aligned input features × 762 held-out grains = 5,334 paired observations (100% coverage, no unmatched examples).
- Overall observation-weighted mean absolute model-effect difference 0.08684 probability units; absolute feature-mean rank correlation 0.5357.
- All seven features flagged for review: two exceed the mean-shift threshold; seven show at least one qualifying sign reversal. No missing inputs or spread flags.
- Valid report with `review_required=true`; actual `--fail-on-change` shell exit code 1, as designed.

| Feature | Baseline logistic mean effect | Candidate forest mean effect | Mean paired change | Nominal 95% paired bootstrap interval | Sign reversals |
|---|---:|---:|---:|---:|---:|
| Major axis length | .00601 | .17902 | +.17301 | [.16028,.18610] | 39 |
| Perimeter | .03387 | .18203 | +.14816 | [.13817,.15823] | 30 |
| Convex area | .07317 | .11214 | +.03896 | [.03162,.04635] | 65 |
| Area | .00061 | .06057 | +.05996 | [.05370,.06557] | 82 |
| Eccentricity | .03646 | .04682 | +.01036 | [.00558,.01488] | 75 |
| Minor axis length | -.00100 | .02609 | +.02709 | [.02378,.03012] | 264 |
| Extent | -.00046 | -.00169 | -.00122 | [-.00300,.00052] | 111 |

The two models have similar full held-out accuracy but materially differing sensitivity, notably major-axis length and perimeter. Input features are correlated; single-feature median overrides can yield out-of-distribution combinations. Intervals are descriptive, assume independent trials, and lack multiple-comparison correction; these are neither causal estimates nor proof of model internals. Operational review should investigate sensitivity, input measurement quality, and external batch validation. TraceLens report SHA-256 `8733352ee30b5e9265a38923d48d01c844488b7ff5f28b6808c4b7c494c09fa4`.

Companion tool results: [AbstentionEval rice-grain study](https://github.com/Saldwais/AbstentionEval/blob/main/validation/rice-grain-case-study.md).

## Provenance and predeclared protocol (2026-12-27 UTC)

External real-data project: [UCI Rice (Cammeo and Osmancik)](https://archive.ics.uci.edu/dataset/545/rice-cammeo-and-osmancik), DOI [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z), CC BY 4.0. Credit: Ilkay Cinar and Murat Koklu, *Classification of Rice Varieties Using Artificial Intelligence Methods* (2019), DOI [10.18201/ijisae.2019355381](https://doi.org/10.18201/ijisae.2019355381). The seven numerical shape measurements were derived from actual images of 3,810 rice grains of two varieties. No raw data or images are redistributed here, no personal data is involved.

- Archive `rice+cammeo+and+osmancik.zip` SHA-256: `fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9`. Input `Rice_Cammeo_Osmancik.arff`.
- Python 3.12.16, numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0, CPU only, no paid APIs.
- Predeclared stratified row split: 2,286 train, 762 threshold tuning, 762 held-out test. Seeds 20261227 and 20261228. All three splits disjoint and no exact duplicate feature vectors. Biological batches/farms are not available for group splitting; independence beyond disjoint exact rows is unverified.
- Actual fitted models: standard-scaled logistic regression and random forest (100 trees, max depth 8). Use max class probability as estimated correctness confidence, not a separately calibrated score; correctness is evaluated against the original class label.
- For each single-input perturbation, replace exactly one of seven measurements by its training median, measure change in true-label probability (unperturbed minus perturbed), and pair on held-out grain and input feature. All perturbations are artificial, while the starting grains and labels are actual. Some perturbed feature combinations may be physically implausible.
- AbstentionEval `bd54ff6244ec1fcb7ea6bf407009d8f9b99f92a7` (64/64 unit tests rerun); TraceLens `e9af65fa2b986a0aac93d457300d34f455a2461d` (39/39 rerun). Both public Basic versions downloaded from commit-specific GitHub tarballs.

## Reproduction

In an empty working directory, use Python with the pinned dependencies above. Download the original data and immutable tool revisions:

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip' -o rice.zip
for spec in 'AbstentionEval bd54ff6244ec1fcb7ea6bf407009d8f9b99f92a7' 'TraceLens e9af65fa2b986a0aac93d457300d34f455a2461d'; do
  set -- $spec
  mkdir "$1"
  curl -fL "https://codeload.github.com/Saldwais/$1/tar.gz/$2" -o "$1.tar.gz"
  tar xzf "$1.tar.gz" -C "$1" --strip-components=1
done
```

Save the following exactly as `reproduce.py`. Actual script SHA256 `f199dec5a86e4125021055ad820b214d5bfff70d6ca6184651b4e93770f29580`.

```python
"""Protocol frozen before training and output inspection.
60/20/20 stratified random split, seed 20261227; no tuning on holdout.
Compare scaled logistic regression and 100-tree forest(max_depth=8).
Policy risk <=5%, coverage >=60% using conservative Wilson tuning.
TraceLens flags: mean shift >.10, spread >.20, sign-epsilon .001.
700 bootstrap replicates, seed 42. Each heldout grain is one paired trial;
single-feature median replacement using training fold medians.
"""
import csv, json, zipfile, io, hashlib
from pathlib import Path
import numpy as np
from scipy.io.arff import loadarff
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import __version__ as sklearn_version
p=Path(__file__).resolve().parent
raw=(p/"rice.zip").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9"
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    data,meta=loadarff(io.StringIO(z.read("Rice_Cammeo_Osmancik.arff").decode()))
features=list(data.dtype.names[:-1])
X=np.column_stack([data[f] for f in features])
y=np.array([v.decode() for v in data["Class"]])
assert X.shape==(3810,7)
assert np.isfinite(X).all()
assert len(np.unique(X,axis=0))==len(X) # no exact duplicate feature rows
train,rest=train_test_split(np.arange(len(X)),test_size=.4,random_state=20261227,stratify=y)
tune,test=train_test_split(rest,test_size=.5,random_state=20261228,stratify=y[rest])
assert not (set(train)&set(tune) or set(train)&set(test) or set(tune)&set(test))
print("sizes",len(train),len(tune),len(test), "versions",sklearn_version,np.__version__)
models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=20261227)),
        "forest":RandomForestClassifier(n_estimators=100,max_depth=8,random_state=20261227,n_jobs=1)}
med=np.median(X[train],axis=0)
for name,m in models.items():
    m.fit(X[train],y[train])
    for split,idx in [("tune",tune),("test",test)]:
        probs=m.predict_proba(X[idx])
        pred=m.classes_[probs.argmax(1)]
        with (p/f"{name}-{split}.csv").open("w",newline="") as fp:
            w=csv.writer(fp); w.writerow(["id","confidence","correct"])
            w.writerows((f"grain-{i}",float(c),int(pr==y[i])) for i,c,pr in zip(idx,probs.max(1),pred))
    target=np.searchsorted(m.classes_,y[test])
    orig=m.predict_proba(X[test])[np.arange(len(test)),target]
    with (p/f"{name}-trace.csv").open("w",newline="") as fp:
        w=csv.writer(fp);w.writerow(["layer","feature","trial","value"])
        for j,feat in enumerate(features):
            altered=X[test].copy();altered[:,j]=med[j]
            prob=m.predict_proba(altered)[np.arange(len(test)),target]
            w.writerows(("input",feat,f"grain-{i}",float(delta)) for i,delta in zip(test,orig-prob))
```

Run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py
for m in logistic forest; do
  PYTHONPATH="$PWD/AbstentionEval" python -m abstention_eval "$m-tune.csv" --heldout "$m-test.csv" --target-risk .05 --min-coverage .6 --conservative --output "$m.json"
done
PYTHONPATH="$PWD/TraceLens" python -m tracelens logistic-trace.csv forest-trace.csv --delta-threshold .1 --spread-threshold .2 --sign-epsilon .001 --bootstrap-samples 700 --bootstrap-seed 42 --confidence .95 --output traces.json --fail-on-change
```

TraceLens last command is expected to exit 1 (review required, valid report). Run from a fresh directory because report output refuses overwrite. Floating-point details may vary between platforms.
