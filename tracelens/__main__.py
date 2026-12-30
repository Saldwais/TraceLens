"""TraceLens command line."""
import argparse
import csv
import json
import sys
from pathlib import Path

from . import __version__, compare, load_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare supplied scalar interpretability traces.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--delta-threshold", type=float, default=0.1)
    parser.add_argument("--spread-threshold", type=float, default=0.2)
    parser.add_argument("--sign-epsilon", type=float, default=1e-9)
    parser.add_argument("--bootstrap-samples", type=int, default=0)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output", help="Write JSON to a new file (default stdout); never overwrite.")
    parser.add_argument("--fail-on-change", action="store_true",
                        help="Exit 1 if differences or incomplete trial coverage require review.")
    parser.add_argument("--layer-thresholds", help="JSON layer-specific delta and spread thresholds; adds a per-layer summary.")
    args = parser.parse_args(argv)
    try:
        extra = {}
        if args.layer_thresholds is not None:
            from .layers import load_layer_thresholds
            extra["layer_thresholds"] = load_layer_thresholds(args.layer_thresholds)
        report = compare(load_csv(args.baseline), load_csv(args.candidate), **extra,
                         delta_threshold=args.delta_threshold, spread_threshold=args.spread_threshold,
                         sign_epsilon=args.sign_epsilon, bootstrap_samples=args.bootstrap_samples,
                         bootstrap_seed=args.bootstrap_seed, confidence=args.confidence)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            with Path(args.output).open("x", encoding="utf-8") as stream:
                stream.write(output)
        else:
            sys.stdout.write(output)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"tracelens: {exc}", file=sys.stderr)
        return 2
    return int(args.fail_on_change and report["summary"]["review_required"])


if __name__ == "__main__":
    raise SystemExit(main())
