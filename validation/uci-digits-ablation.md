# External validation: paired real-image classifier ablations

**Executed December 27, 2026 UTC.** Real pretrained-by-us CPU classifiers on independent labeled recorded measurements, not a synthetic attribution fixture. This measures differences in predictive feature-ablation effects; it does not demonstrate causal mechanisms or explain large proprietary language models.

## Provenance and method

- [Optical Recognition of Handwritten Digits, UCI](https://doi.org/10.24432/C50P49), CC BY 4.0. The scikit-learn 1.8.0 [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) supplies 1,797 measured 8×8 digit-feature vectors copied from the UCI dataset's test partition. In this independent proof of concept we re-split those 1,797 samples; this is not a result on the original UCI train/test protocol. SHA-256 of concatenated little-endian float64 feature matrix + little-endian int64 label vector: `f6d9e39f37dc45d327f6db33428ee58970ccceabb2535a5c179de35886b70443`.
- TraceLens [commit a29fc17](https://github.com/Saldwais/TraceLens/commit/a29fc176001109c3e0f0ba525e69abf0f7fafed9). All three local CLI/package source blobs matched the pinned GitHub versions.
- CPU only; Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0, joblib 1.5.3, threadpoolctl 3.6.0.
- One fixed stratified split holds out 360 independently labeled images. Two standard-scaled multinomial logistic regression fits use disjoint training data (718 and 719 respectively), identical settings, no test labels used for fitting. Models achieve 95.8333% and 95.5556% top-1 accuracy on the same held-out images.
- For each fit, image and each of the 64 pixel-block features, measure **p(true class | original input) minus p(true class | one feature replaced with the pooled training-only mean)**. This is a signed marginal perturbation effect; held-out label is used only to score the same class on both models. Trial ID = same held-out sample, feature ID = same pixel-block coordinate, group = pixel. The comparison is meaningful only under this correspondence, scoring rule and common reference.
- Diagnostic review thresholds: mean delta 0.02, delta spread 0.05, sign epsilon 0.001. These are chosen exploratory thresholds, not statistical significance or calibrated safety cutoffs.

## Observed CLI results

| Metric | Identical real trace control | Two independently fit models |
|---|---:|---:|
| Observations per model | 23,040 | 23,040 |
| Paired observations | 23,040 | 23,040 |
| Paired coverage (both) | 100% | 100% |
| Compared features | 64 | 64 |
| Mean absolute paired delta | 0 | 0.0110503072 |
| Spearman rank correlation, absolute feature means | 1 | 0.8792945488 |
| Flagged features | 0 | 54 |
| Review required | false | true |
| CLI exit with --fail-on-change | 0 | 1 |

The review result is intentional, not a CLI failure. Nearly identical classification accuracy does not imply identical per-feature perturbation effects. The identical-trace control returned zero drift; the independent-fit comparison flagged 54 features at these diagnostic settings. For instance pixel group r5c3 had mean absolute delta 0.0287338 and 29 sign reversals under epsilon 0.001. Independent NumPy calculation of all 23,040 paired absolute deltas gave 0.011050307209812538, matching the CLI at floating-point tolerance. No raw data or per-image predictions are redistributed. No API calls, paid GPU or external model required.

Limits: two training fits, not a large sample of independent model training runs; correlated features, common held-out observations, perturbations that may alter the data manifold; image data is not an LLM. Changes are descriptive and do not establish causality, model harm, statistical significance, or production interpretability. There is no writer-group split guarantee within scikit-learn's bundled subset.

## Reproduction

Use a fresh Linux working directory. The following command installs free scientific dependencies; script uses Linux memory-only file descriptors for the actual CLI CSV input. Run from the parent of `TraceLens/`. Floating-point rounding can vary by BLAS/platform.

```sh
git clone https://github.com/Saldwais/TraceLens.git
git -C TraceLens checkout a29fc176001109c3e0f0ba525e69abf0f7fafed9
python -m pip install scikit-learn==1.8.0 numpy==2.3.5 scipy==1.17.0 joblib==1.5.3 threadpoolctl==3.6.0
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce_digits.py
```

Save this code as `reproduce_digits.py` in the surrounding directory:

```python
import os,csv,io,subprocess,sys,json,hashlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
data=load_digits();X,y=data.data,data.target
digest=hashlib.sha256(np.asarray(X,dtype='<f8').tobytes()+np.asarray(y,dtype='<i8').tobytes()).hexdigest()
print('dataset',X.shape,'digest',digest)
train,test=train_test_split(np.arange(len(X)),test_size=.2,random_state=42,stratify=y)
a,b=train_test_split(train,test_size=.5,random_state=43,stratify=y[train])
assert not (set(a)&set(b)|set(a)&set(test)|set(b)&set(test))
# A common replacement baseline from training-only data fixes the ablation reference across both fits.
ref=X[train].mean(axis=0)
def trace(ids):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000,random_state=42))
    model.fit(X[ids],y[ids]); xt=X[test]
    baseline=model.predict_proba(xt)[np.arange(len(test)),y[test]]
    records=[]
    for col in range(X.shape[1]):
        x=xt.copy();x[:,col]=ref[col]
        after=model.predict_proba(x)[np.arange(len(test)),y[test]]
        records.extend(('pixel',f'r{col//8}c{col%8}',f'obs-{i}',repr(float(v))) for i,v in zip(test,baseline-after))
    print('train',len(ids),'test',len(test),'accuracy',float(np.mean(model.predict(xt)==y[test])),'trace observations',len(records))
    return records
left,right=trace(a),trace(b)
def run(l,r,flags=()):
    fds=[]
    try:
      for rows in (l,r):
        s=io.StringIO();w=csv.writer(s);w.writerow(['layer','feature','trial','value']);w.writerows(rows)
        fd=os.memfd_create('trace');fds.append(fd);os.write(fd,s.getvalue().encode());os.lseek(fd,0,0)
      result=subprocess.run([sys.executable,'-m','tracelens',*('/proc/self/fd/'+str(f) for f in fds),'--delta-threshold','0.02','--spread-threshold','0.05','--sign-epsilon','0.001',*flags],cwd='TraceLens',pass_fds=fds,capture_output=True,text=True)
      assert result.returncode in (0,1),result.stderr
      doc=json.loads(result.stdout)
      print('exit',result.returncode,'keys',list(doc),'summary',doc['summary'])
      print('details keys',list(doc.get('features',[{}])[0]) if isinstance(doc.get('features'),list) else 'unknown')
      return doc
    finally:
      for f in fds:os.close(f)
same=run(left,left,['--fail-on-change'])
actual=run(left,right,['--fail-on-change'])
print('actual feature sample',str(actual.get('features','notfound'))[:2600])
assert not same['summary']['review_required']
delta=np.array([float(r[-1])-float(l[-1]) for l,r in zip(left,right)])
print('independent aggregate MAE',float(np.mean(np.abs(delta))))
```
