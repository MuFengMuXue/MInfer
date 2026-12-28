"""Apply fast/slow screening rules to output produced by measure.py.

Fast screening removes obvious regressions and incorrect arms. Slow screening requires a
median speedup, enough stable visits, robust wins against the baseline distribution, and a
paired sign test. Byte-inexact arms are rejected unless --allow-different-numerics is given,
in which case engine-level correctness checks must be supplied separately.
"""

import argparse
import json
import sys

DEFAULT_FAST_MAX_RATIO = 1.02
DEFAULT_SLOW_MIN_WINS = 3
DEFAULT_MIN_STABLE_VISITS = 3
DEFAULT_SIGN_SUSPECT = 0.55


def ratio_sort_key(entry):
    value = entry.get("median_ratio")
    if value is None:
        value = entry.get("median_ratio_p10")
    return value if value is not None else float("inf")


def filter_fast(aggregate, max_ratio, min_stable, require_exact):
    kept = []
    dropped = []

    for arm, info in sorted(aggregate.items()):
        proj = info.get("proj")
        if require_exact and not info.get("exact_all"):
            dropped.append({
                "arm": arm,
                "proj": proj,
                "why": "diff",
                "detail": "%s visit(s) differ byte-wise" % info.get("n_diff"),
            })
            continue

        if info.get("n_stable", 0) < min_stable:
            dropped.append({
                "arm": arm,
                "proj": proj,
                "why": "unstable",
                "detail": "only %s stable visits" % info.get("n_stable"),
            })
            continue

        ratio = info.get("median_ratio_p10")
        if ratio is None:
            ratio = info.get("median_ratio")
        if ratio is None or ratio > max_ratio:
            dropped.append({
                "arm": arm,
                "proj": proj,
                "why": "slow",
                "detail": "p10 ratio %s > %.3f" % (ratio, max_ratio),
            })
            continue

        kept.append({
            "arm": arm,
            "proj": proj,
            "median_ratio": info.get("median_ratio"),
            "median_ratio_p10": ratio,
            "median_us": info.get("median_us"),
            "bitwise": bool(info.get("exact_all")),
        })

    kept.sort(key=ratio_sort_key)
    return kept, dropped


def judge_slow(aggregate, min_wins, min_stable, sign_suspect, require_exact):
    passed = []
    failed = []
    leaning = []

    for arm, info in sorted(aggregate.items()):
        proj = info.get("proj")
        hard_failures = []

        if require_exact and not info.get("exact_all"):
            hard_failures.append("diff(%s)" % info.get("n_diff"))
        if info.get("n_stable", 0) < min_stable:
            hard_failures.append("unstable(%s)" % info.get("n_stable"))
        median_ratio = info.get("median_ratio")
        if median_ratio is None or median_ratio >= 1.0:
            hard_failures.append("median_not_better(%s)" % median_ratio)

        if hard_failures:
            failed.append({
                "arm": arm,
                "proj": proj,
                "why": ";".join(hard_failures),
                "median_ratio": median_ratio,
                "wins": info.get("n_wins"),
                "robust_wins": info.get("n_robust_wins", 0),
            })
            continue

        entry = {
            "arm": arm,
            "proj": proj,
            "median_ratio": median_ratio,
            "median_us": info.get("median_us"),
            "wins": info.get("n_wins"),
            "robust_wins": info.get("n_robust_wins", 0),
            "sign_frac": info.get("sign_frac"),
            "n": info.get("n"),
            "exact_all": info.get("exact_all"),
            "bitwise": bool(info.get("exact_all")),
        }

        warnings = []
        if info.get("n_robust_wins", 0) < min_wins:
            warnings.append(
                "robust_wins(%s<%s)" % (info.get("n_robust_wins", 0), min_wins)
            )
        sign = info.get("sign_frac")
        if sign is None:
            warnings.append("no_pair_data")
        elif sign < sign_suspect:
            warnings.append("sign_near_half")

        if warnings:
            entry["suspect"] = True
            entry["why"] = ";".join(warnings)
            leaning.append(entry)
        else:
            passed.append(entry)

    passed.sort(key=ratio_sort_key)
    leaning.sort(key=ratio_sort_key)
    return passed, failed, leaning


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Screen MInfer kernel probe measurements"
    )
    parser.add_argument("--input", required=True, help="JSON file from measure.py")
    parser.add_argument("--stage", choices=["fast", "slow"], required=True)
    parser.add_argument("--max-ratio", type=float, default=DEFAULT_FAST_MAX_RATIO)
    parser.add_argument("--min-wins", type=int, default=DEFAULT_SLOW_MIN_WINS)
    parser.add_argument("--min-stable", type=int, default=DEFAULT_MIN_STABLE_VISITS)
    parser.add_argument("--sign-suspect", type=float, default=DEFAULT_SIGN_SUSPECT)
    parser.add_argument(
        "--allow-different-numerics", action="store_true",
        help="permit non-byte-exact candidates; requires separate correctness evidence",
    )
    args = parser.parse_args(argv)

    with open(args.input, "r", encoding="utf-8") as handle:
        document = json.load(handle)

    aggregate = document.get("agg", {})
    require_exact = not args.allow_different_numerics
    noise = document.get("noise")

    if noise == "PAUSE":
        report = {
            "stage": args.stage,
            "paused": True,
            "noise": "PAUSE",
            "note": "stall/preempt ratio is too high; re-measure before judging",
            "keep": [],
            "drop": [],
            "passed": [],
            "failed": [],
            "leaning": [],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2

    if args.stage == "fast":
        kept, dropped = filter_fast(
            aggregate, args.max_ratio, args.min_stable, require_exact
        )
        report = {
            "stage": "fast",
            "noise": noise,
            "keep": kept,
            "drop": dropped,
        }
    else:
        passed, failed, leaning = judge_slow(
            aggregate, args.min_wins, args.min_stable, args.sign_suspect, require_exact
        )
        report = {
            "stage": "slow",
            "noise": noise,
            "passed": passed,
            "failed": failed,
            "leaning": leaning,
        }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
