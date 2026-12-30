import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from tracelens import compare

class LayerThresholdTests(unittest.TestCase):
    def setUp(self):
        self.a = {("early", "f"): {"1": 1.0, "2": 1.0},
                  ("late", "f"): {"1": 1.0, "2": 1.0}}
        self.b = {("early", "f"): {"1": 1.5, "2": 1.5},
                  ("late", "f"): {"1": 1.5, "2": 1.5}}

    def test_only_configured_layer_changes_and_equality_is_allowed(self):
        out = compare(self.a, self.b, layer_thresholds={"early": {"delta_threshold": 0.5}})
        features = {r["layer"]: r for r in out["features"]}
        self.assertEqual(features["early"]["flags"], [])
        self.assertEqual(features["late"]["flags"], ["mean_shift"])
        layers = {r["layer"]: r for r in out["layers"]}
        self.assertFalse(layers["early"]["review_required"])
        self.assertTrue(layers["late"]["review_required"])
        self.assertEqual(layers["early"]["spread_threshold"], 0.2)
        self.assertNotIn("layers", compare(self.a, self.b))

    def test_layer_override_keeps_missing_data_and_spread_checks(self):
        self.a[("early", "missing")] = {"1": 2.0}
        self.b[("late", "f")] = {"1": 1.0, "2": 2.0}
        out = compare(self.a, self.b, layer_thresholds={
            "early": {"delta_threshold": 10},
            "late": {"spread_threshold": 0.1, "delta_threshold": 10}})
        layers = {r["layer"]: r for r in out["layers"]}
        self.assertTrue(layers["early"]["review_required"])
        self.assertEqual(layers["early"]["baseline_observations"], 3)
        self.assertEqual(layers["early"]["paired_observations"], 2)
        late = next(r for r in out["features"] if r["layer"] == "late")
        self.assertIn("variable_delta", late["flags"])

    def test_invalid_overrides_are_rejected(self):
        for config in ({}, [], {"typo": {"delta_threshold": 1}},
                       {"early": {}}, {"early": {"unknown": 1}},
                       {"early": {"delta_threshold": -1}},
                       {"early": {"delta_threshold": True}},
                       {"early": {"spread_threshold": float("nan")}}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                compare(self.a, self.b, layer_thresholds=config)

    def test_cli_applies_thresholds_to_exit_status(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a, b, cfg = tmp / "a.csv", tmp / "b.csv", tmp / "cfg.json"
            a.write_text("layer,feature,trial,value\nL,f,1,1\n")
            b.write_text("layer,feature,trial,value\nL,f,1,2\n")
            cmd = [sys.executable, "-m", "tracelens", str(a), str(b),
                   "--layer-thresholds", str(cfg), "--fail-on-change"]
            for text, expected in [
                ('{"L":{"delta_threshold":2}}', 0),
                ('{"L":{"delta_threshold":0.1}}', 1),
                ('{"L":{"delta_threshold":2,"delta_threshold":3}}', 2),
                ("null", 2),
            ]:
                with self.subTest(text=text):
                    cfg.write_text(text)
                    p = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
                    self.assertEqual(p.returncode, expected, p.stderr)
