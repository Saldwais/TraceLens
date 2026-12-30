# Verification results — December 30, 2026

Recorded: 2026-12-30 15:57 CST (America/Chicago, local clock).
Base commit: `6958acdde5ae58894171db69b7cc5849c89895d8`. Tests cover the working changes on branch `grok/develop-and-evidence`, before the evidence commit.

## Change

Added `--layer-thresholds` for different layer scales and a per-layer summary, preserving sign-reversal and missing-data checks.

## Results

| Command (from repository root) | Tests | Result | Exit code |
|---|---:|---|---:|
| `python3 -m unittest discover -s tests -v` | 43 | 43 passed, 0 skipped, 0 failed | 0 |

Baseline: 39 tests. Final: 43 tests (4 added).

## Environment and limitations

- Linux; Python 3.13.5.
- Comparisons describe supplied scalar data and do not establish causality. No model was run.
- No paid API calls were made.
