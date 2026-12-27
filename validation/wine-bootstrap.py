"""Optional external validation on UCI wine chemical analysis data (no dataset redistributed)."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
data = load_wine()
X, y = data.data, data.target
assert X.shape == (178, 13) and y.shape == (178,)
print("dataset_array_sha256", hashlib.sha256(X.astype("<f8").tobytes()+y.astype("<i8").tobytes()).hexdigest(),
      "sklearn", sklearn.__version__, "numpy", np.__version__)
def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(("layer","feature","trial","value"));w.writerows(rows)
def observe(model, rows, baselines):
    orig = model.predict_proba(X[rows])[np.arange(len(rows)), y[rows]]
    output=[]
    for i,name in enumerate(data.feature_names):
        ablated = X[rows].copy(); ablated[:,i] = baselines[i]
        changed = model.predict_proba(ablated)[np.arange(len(rows)), y[rows]]
        output.extend(("chemistry",name,str(j),float(d)) for j,d in zip(rows,orig-changed))
    return output
def run(a,b):
    proc=subprocess.run([sys.executable,"-m","tracelens",str(a),str(b),"--bootstrap-samples","1000",
                         "--bootstrap-seed","42","--delta-threshold","0.02","--spread-threshold","0.1",
                         "--fail-on-change"],cwd=ROOT,capture_output=True,text=True)
    assert proc.returncode in (0,1),proc.stderr
    return proc.returncode, json.loads(proc.stdout)
for seed in (17,29,43):
    train, held = train_test_split(np.arange(len(y)), test_size=.30, random_state=seed, stratify=y)
    assert not set(train)&set(held)
    baseline = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed))
    candidate = RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=1,max_features="sqrt")
    baseline.fit(X[train],y[train]);candidate.fit(X[train],y[train])
    ablation_values=np.median(X[train],axis=0)
    a,b=observe(baseline,held,ablation_values),observe(candidate,held,ablation_values)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d);pa=p/"a.csv";pb=p/"b.csv";pc=p/"control.csv"
        write(pa,a);write(pb,b);write(pc,b[:-1])
        status,r=run(pa,pb); identity,ident=run(pa,pa);missing,miss=run(pa,pc)
        assert identity==0 and ident["summary"]["flagged_features"]==0
        assert all(f["paired_mean_delta_bootstrap_interval"]==[0,0] for f in ident["features"])
        assert missing==1 and miss["summary"]["candidate_pair_coverage"]==1 and miss["summary"]["baseline_pair_coverage"]<1
        assert r["summary"]["paired_observations"]==len(held)*13
        data_b={(row[1],row[2]):row[3] for row in b}
        for feature in r["features"]:
            deltas=[data_b[(row[1],row[2])]-row[3] for row in a if row[1]==feature["feature"]]
            assert np.isclose(np.mean(deltas),feature["mean_delta"])
            ci=feature["paired_mean_delta_bootstrap_interval"]
            assert ci[0]<=ci[1] and min(deltas)-1e-12<=ci[0]<=max(deltas)+1e-12 and min(deltas)-1e-12<=ci[1]<=max(deltas)+1e-12
        excludes=sum(f["paired_mean_delta_bootstrap_interval"][0]>0 or f["paired_mean_delta_bootstrap_interval"][1]<0 for f in r["features"])
        print(json.dumps({"seed":seed,"trained":len(train),"heldout":len(held),
                          "logistic_accuracy":baseline.score(X[held],y[held]),"forest_accuracy":candidate.score(X[held],y[held]),
                          "pairs":r["summary"]["paired_observations"],"flagged":r["summary"]["flagged_features"],
                          "MAE":r["summary"]["observation_weighted_mean_absolute_delta"],"rank":r["summary"]["absolute_feature_mean_rank_correlation"],
                          "marginal_intervals_excluding_zero":excludes,"identical_exit":identity,"missing_exit":missing,"comparison_exit":status}))
