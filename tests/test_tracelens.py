import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tracelens import compare, load_csv
from tracelens.core import _spearman

ROOT = Path(__file__).resolve().parents[1]


def trace(*scores, name="f", layer="l"):
    return {(layer, name): {f"t{i}": n for i, n in enumerate(scores)}}


class CompareTests(unittest.TestCase):
    def test_identical(self):
        data = trace(1, 2, 3)
        r = compare(data, data)
        self.assertFalse(r["summary"]["review_required"])
        self.assertEqual(r["summary"]["observation_weighted_mean_absolute_delta"], 0)
        self.assertEqual(r["features"][0]["delta_sample_std"], 0)

    def test_mean_delta_and_mae_distinct(self):
        r = compare(trace(0, 2), trace(2, 0))
        row = r["features"][0]
        self.assertEqual(row["mean_delta"], 0)
        self.assertEqual(row["mean_absolute_delta"], 2)
        self.assertEqual(row["max_absolute_delta"], 2)
        self.assertAlmostEqual(row["delta_sample_std"], math.sqrt(8))
        self.assertEqual(row["flags"], ["variable_delta"])

    def test_single_pair_spread_undefined(self):
        row = compare(trace(1), trace(1.25))["features"][0]
        self.assertIsNone(row["delta_sample_std"])
        self.assertEqual(row["flags"], ["mean_shift"])

    def test_delta_boundary_is_strict(self):
        r = compare(trace(0), trace(0.25), delta_threshold=0.25)
        self.assertFalse(r["summary"]["review_required"])

    def test_spread_boundary_is_strict(self):
        r = compare(trace(0, 0), trace(-1, 1), spread_threshold=math.sqrt(2))
        self.assertFalse(r["summary"]["review_required"])

    def test_sign_reversal_non_negligible(self):
        r = compare(trace(-2, 2, 0.0001, 0), trace(2, -2, -0.0001, -3),
                    sign_epsilon=0.001, delta_threshold=10, spread_threshold=100)
        self.assertEqual(r["features"][0]["sign_reversal_count"], 2)
        self.assertEqual(r["features"][0]["flags"], ["sign_reversal"])

    def test_missing_trials_do_not_impute_zero(self):
        a, b = {("l","f"): {"a": 100, "b": 2}}, {("l","f"): {"c": -100, "b": 2}}
        r = compare(a, b)
        self.assertEqual(r["summary"]["paired_observations"], 1)
        self.assertEqual(r["summary"]["baseline_pair_coverage"], 0.5)
        self.assertEqual(r["summary"]["observation_weighted_mean_absolute_delta"], 0)
        self.assertEqual(r["features"][0]["baseline_only_trials"], ["a"])
        self.assertEqual(r["features"][0]["candidate_only_trials"], ["c"])
        self.assertEqual(r["features"][0]["flags"], ["trial_mismatch"])

    def test_missing_features(self):
        r = compare(trace(1, name="a"), trace(2, name="b"))
        self.assertEqual(r["features"], [])
        self.assertEqual(r["summary"]["union_features"], 2)
        self.assertEqual(r["summary"]["feature_pair_coverage"], 0)
        self.assertIsNone(r["summary"]["observation_weighted_mean_absolute_delta"])
        self.assertEqual(r["unmatched"]["baseline_only_features"], [{"layer":"l","feature":"a"}])
        self.assertEqual(r["unmatched"]["candidate_only_features"], [{"layer":"l","feature":"b"}])
        self.assertTrue(r["summary"]["review_required"])

    def test_common_feature_disjoint_trials(self):
        r = compare({("l","f"): {"a": 1}}, {("l","f"): {"b": 9}})
        self.assertEqual(r["summary"]["paired_observations"], 0)
        self.assertEqual(len(r["unmatched"]["features_without_paired_trials"]), 1)
        self.assertTrue(r["summary"]["review_required"])

    def test_same_feature_name_distinct_layers(self):
        a = {("x","f"):{"a":1}, ("y","f"):{"a":5}}
        b = {("x","f"):{"a":5}, ("y","f"):{"a":1}}
        r = compare(a, b)
        self.assertEqual(r["summary"]["compared_features"], 2)
        self.assertEqual(r["summary"]["absolute_feature_mean_rank_correlation"], -1)

    def test_observation_weighted_mae(self):
        a = {**trace(0,0,0,name="a"), **trace(0,name="b")}
        b = {**trace(2,2,2,name="a"), **trace(6,name="b")}
        r = compare(a,b)
        self.assertEqual(r["summary"]["observation_weighted_mean_absolute_delta"],3)
        self.assertEqual([row["feature"] for row in r["features"]], ["b","a"])

    def test_tied_ranks_and_constant(self):
        self.assertAlmostEqual(_spearman([1,1,2],[4,4,9]), 1)
        self.assertAlmostEqual(_spearman([1,1,2],[9,9,4]), -1)
        self.assertIsNone(_spearman([1,1],[4,5]))
        self.assertIsNone(_spearman([1],[2]))

    def test_repeatable_sorting(self):
        a = {**trace(0,name="b"), **trace(0,name="a")}
        b = {**trace(1,name="b"), **trace(-1,name="a")}
        self.assertEqual([row["feature"] for row in compare(a,b)["features"]], ["a","b"])

    def test_invalid_thresholds(self):
        for n in [-1, math.nan, math.inf, True, "abc", 1e101]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                compare(trace(1), trace(1), delta_threshold=n)
        for name in ("spread_threshold", "sign_epsilon"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                compare(trace(1), trace(1), **{name: -0.1})

    def test_invalid_library_input(self):
        for t in [{}, {("l", "f"): {}}, {"not a tuple": {"a":1}},
                  {("l","f"): {"a": float("nan")}}, {("l","f"): {" ":3}},
                  {("l","f"): {"a":1, " a":2}}, {("l","f"): {"a":True}},
                  {("l","f"):{"a":3}, (" l","f"):{"a":6}}]:
            with self.subTest(t=t), self.assertRaises(ValueError):
                compare(t, trace(1))

    def test_large_finite_values(self):
        r = compare(trace(-1e100, 1e100), trace(1e100, -1e100))
        self.assertEqual(r["features"][0]["max_absolute_delta"], 2e100)
        json.dumps(r, allow_nan=False)

    def test_demo_results(self):
        r = compare(load_csv(ROOT/"examples/baseline.csv"), load_csv(ROOT/"examples/candidate.csv"))
        self.assertEqual(r["summary"]["paired_observations"],7)
        self.assertEqual(r["summary"]["baseline_observations"],9)
        self.assertEqual(r["summary"]["candidate_observations"],9)
        self.assertTrue(r["summary"]["review_required"])
        shape = next(row for row in r["features"] if row["feature"]=="shape")
        self.assertAlmostEqual(shape["mean_delta"],-0.225)
        self.assertEqual(shape["flags"], ["mean_shift"])


class BootstrapTests(unittest.TestCase):
    def test_constant_interval(self):
        r = compare(trace(0, 0, 0), trace(2, 2, 2), bootstrap_samples=100)
        self.assertEqual(r["features"][0]["paired_mean_delta_bootstrap_interval"], [2, 2])
    def test_zero_identity(self):
        d = trace(1, 2, 3)
        r = compare(d,d,bootstrap_samples=100)
        self.assertEqual(r["features"][0]["paired_mean_delta_bootstrap_interval"], [0,0])
        self.assertFalse(r["summary"]["review_required"])
    def test_single_pair_null_and_unpaired_excluded(self):
        a = {("l","f"):{"t":1,"x":999}}
        b = {("l","f"):{"t":2}}
        r = compare(a,b,bootstrap_samples=100)
        self.assertIsNone(r["features"][0]["paired_mean_delta_bootstrap_interval"])
    def test_deterministic_interval(self):
        a,b = trace(1,2,3,4),trace(4,0,7,1)
        self.assertEqual(compare(a,b,bootstrap_samples=500,bootstrap_seed=19), compare(a,b,bootstrap_samples=500,bootstrap_seed=19))
    def test_flags_unchanged(self):
        a,b = trace(0,2),trace(2,0)
        self.assertEqual(compare(a,b)["summary"],compare(a,b,bootstrap_samples=100)["summary"])
    def test_coverage_not_imputed(self):
        a = {("l","f"):{"a":100,"b":2,"c":2}}
        b = {("l","f"):{"b":3,"c":3,"d":-100}}
        row = compare(a,b,bootstrap_samples=100)["features"][0]
        self.assertEqual(row["paired_mean_delta_bootstrap_interval"], [1,1])
        self.assertIn("trial_mismatch",row["flags"])
    def test_default_preserves_schema(self):
        r = compare(trace(1),trace(2))
        self.assertNotIn("bootstrap", r)
        self.assertNotIn("paired_mean_delta_bootstrap_interval",r["features"][0])
    def test_bad_bootstrap_options(self):
        for opts in ({"bootstrap_samples":99},{"bootstrap_samples":10001},
                     {"bootstrap_samples":True},{"bootstrap_seed":True},
                     {"confidence":1}, {"confidence":0.4},{"confidence":float("nan")}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                compare(trace(1),trace(2),**opts)
    def test_budget_rejects_excess(self):
        a = trace(*range(2001))
        with self.assertRaisesRegex(ValueError,"budget"):
            compare(a,a,bootstrap_samples=10000)
    def test_cli_bootstrap(self):
        cmd=[sys.executable,"-m","tracelens","examples/baseline.csv","examples/candidate.csv","--bootstrap-samples","100"]
        out=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(out.returncode,0)
        self.assertEqual(json.loads(out.stdout)["bootstrap"]["samples"],100)


class CSVTests(unittest.TestCase):
    def parse(self, content):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"trace.csv"
            p.write_text(content, encoding="utf-8")
            return load_csv(p)

    def test_header_order_bom_and_space(self):
        self.assertEqual(self.parse("\ufefftrial,value,feature,layer\n t1 ,0.5, f ,l\n"),
                         {("l","f"):{"t1":0.5}})

    def test_quoted_commas(self):
        self.assertEqual(self.parse('layer,feature,trial,value\nl,"shape,texture",t,1\n'),
                         {("l","shape,texture"):{"t":1}})

    def test_duplicate_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.parse("layer,feature,trial,value\nl,f,t,1\n l,f,t,2\n")

    def test_missing_or_extra_fields(self):
        for text in [
            "layer,feature,trial,value\nl,f,t\n",
            "layer,feature,trial,value\nl,f,t,1,extra\n",
            "layer,feature,trial,value,extra\nl,f,t,1,extra\n",
            "layer,feature,trial,trial\nl,f,t,1\n",
            "layer,feature,trial,value\n",
            "",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)

    def test_non_numeric_and_out_of_range(self):
        for value in ["NaN", "Infinity","-Infinity","x","1e200",""]:
            with self.subTest(value=value),self.assertRaises(ValueError):
                self.parse("layer,feature,trial,value\nl,f,t," + value + "\n")

    def test_blank_and_long_label(self):
        for label in ["", " ", "A"*129]:
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.parse(f"layer,feature,trial,value\nl,{label},t,1\n")

    def test_invalid_quotes(self):
        with self.assertRaises(csv.Error):
            self.parse('layer,feature,trial,value\nl,"unfinished,t,1\n')


class CLITests(unittest.TestCase):
    def cmd(self, *args):
        return subprocess.run([sys.executable, "-m","tracelens",
            "examples/baseline.csv", "examples/candidate.csv", *args],
            cwd=ROOT, capture_output=True, text=True, check=False)

    def test_json_and_success(self):
        result = self.cmd()
        self.assertEqual(result.returncode,0)
        self.assertEqual(json.loads(result.stdout)["summary"]["paired_observations"],7)

    def test_regression_gate(self):
        self.assertEqual(self.cmd("--fail-on-change").returncode,1)
        r = subprocess.run([sys.executable,"-m","tracelens","examples/baseline.csv",
            "examples/baseline.csv","--fail-on-change"],cwd=ROOT, capture_output=True)
        self.assertEqual(r.returncode,0)

    def test_invalid_threshold_exit(self):
        r = self.cmd("--delta-threshold", "nan")
        self.assertEqual(r.returncode,2)
        self.assertIn("finite",r.stderr)
        self.assertEqual(r.stdout,"")

    def test_missing_file_exit(self):
        r = subprocess.run([sys.executable,"-m","tracelens","missing.csv",
            "examples/baseline.csv"],cwd=ROOT, capture_output=True)
        self.assertEqual(r.returncode,2)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"report.json"
            self.assertEqual(self.cmd("--output", str(p)).returncode,0)
            self.assertEqual(json.loads(p.read_text())["schema_version"],1)
            p.write_text("keep me")
            self.assertEqual(self.cmd("--output", str(p)).returncode,2)
            self.assertEqual(p.read_text(),"keep me")
