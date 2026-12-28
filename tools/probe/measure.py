"""Run an MInfer probe binary and turn its KI output into an aggregate JSON file.

The 4-line protocol is intentionally simple so any kernel test can emit it:

    KI v=0 L=0 P=gdn arm=lpc8 us=12.3 lo=11.8 hi=13.0 p10=11.9 p90=12.8 exact=1 role=base1
    KI v=0 L=0 P=gdn arm=lpc16 us=10.1 lo=9.8 hi=11.2 p10=9.9 p90=10.7 exact=1 role=cand
    KI_PAIR v=0 L=0 P=gdn arm=lpc16 b=12.3 c=10.1
    #KISUM visits=4 measured=4 total_ms=123.4 preempt=0.015

For every visit the probe is expected to run baseline, candidates, then baseline again
(ABBA). This script compares candidates against the two baseline runs, records whether a
visit was stable, and writes statistics consumed by screen.py.
"""

import argparse
import dataclasses
import json
import os
import re
import statistics
import subprocess
import sys


@dataclasses.dataclass
class Measurement:
    visit: int
    layer: int
    proj: str
    arm: str
    us: float
    lo: float
    hi: float
    p10: float
    p90: float
    exact: int
    role: str


@dataclasses.dataclass
class PairSample:
    visit: int
    proj: str
    arm: str
    baseline: float
    candidate: float


def parse_output(config, text):
    protocol = config["protocol"]
    row_pattern = re.compile(protocol["row_regex"])
    pair_pattern = re.compile(protocol["pair_regex"]) if protocol.get("pair_regex") else None
    summary_pattern = (
        re.compile(protocol["summary_regex"]) if protocol.get("summary_regex") else None
    )

    measurements = []
    pairs = []
    summary = {}

    for line in text.splitlines():
        if pair_pattern:
            match = pair_pattern.search(line)
            if match:
                fields = match.groupdict()
                pairs.append(PairSample(
                    visit=int(fields["visit"]),
                    proj=fields["proj"],
                    arm=fields["arm"],
                    baseline=float(fields["b"]),
                    candidate=float(fields["c"]),
                ))
                continue
        match = row_pattern.search(line)
        if match:
            fields = match.groupdict()
            measurements.append(Measurement(
                visit=int(fields["visit"]),
                layer=int(fields["layer"]),
                proj=fields["proj"],
                arm=fields["arm"],
                us=float(fields["us"]),
                lo=float(fields["lo"]),
                hi=float(fields["hi"]),
                p10=float(fields.get("p10") or fields["lo"]),
                p90=float(fields.get("p90") or fields["hi"]),
                exact=int(fields["exact"]),
                role=fields["role"],
            ))
            continue
        if summary_pattern:
            match = summary_pattern.search(line)
            if match:
                fields = match.groupdict()
                summary = {
                    "visits": int(fields.get("visits", 0)),
                    "measured": int(fields.get("measured", 0)),
                    "total_ms": float(fields.get("total_ms", 0.0)),
                    "preempt_frac": (
                        float(fields["preempt"])
                        if fields.get("preempt") is not None else None
                    ),
                }
    return measurements, pairs, summary


def summarize(measurements, pairs, stable_tolerance):
    grouped = {}
    for item in measurements:
        grouped.setdefault((item.visit, item.proj), []).append(item)

    arm_data = {}
    unstable = []

    for (visit, proj), items in sorted(grouped.items()):
        first = next((x for x in items if x.role == "base1"), None)
        last = next((x for x in items if x.role == "base2"), None)
        if first is None or last is None:
            continue

        baseline_us = 0.5 * (first.us + last.us)
        baseline_lo = min(first.lo, last.lo)
        baseline_hi = max(first.hi, last.hi)
        baseline_p10 = min(first.p10, last.p10)
        baseline_p90 = max(first.p90, last.p90)

        p10_mean = 0.5 * (first.p10 + last.p10)
        drift = abs(last.p10 - first.p10) / p10_mean if p10_mean else 1.0
        is_stable = drift <= stable_tolerance
        if not is_stable:
            unstable.append({
                "visit": visit,
                "proj": proj,
                "drift_p10": round(drift, 4),
            })

        for item in items:
            if item.role in ("base1", "base2"):
                continue
            bucket = arm_data.setdefault((item.arm, proj), {"visits": [], "base": []})
            bucket["visits"].append({
                "visit": visit,
                "layer": item.layer,
                "us": item.us,
                "p10": item.p10,
                "p90": item.p90,
                "exact": item.exact,
                "stable": is_stable,
                "ratio": round(item.us / baseline_us, 4) if baseline_us else None,
                "ratio_p10": (
                    round(item.p10 / baseline_p10, 4) if baseline_p10 else None
                ),
                "win": bool(item.hi < baseline_lo),
                "robust_win": bool(item.p90 < baseline_p10),
                "base_us": round(baseline_us, 3),
                "base_lo": baseline_lo,
                "base_hi": baseline_hi,
                "base_p10": baseline_p10,
                "base_p90": baseline_p90,
            })

    sign_by_visit = {}
    for sample in pairs or []:
        key = (sample.arm, sample.visit, sample.proj)
        scale = max(sample.baseline, sample.candidate)
        if scale == 0 or abs(sample.candidate - sample.baseline) <= 0.005 * scale:
            sign = 0.5
        else:
            sign = 1.0 if sample.candidate < sample.baseline else 0.0
        sign_by_visit.setdefault(key, []).append(sign)

    sign_by_key = {
        key: sum(values) / len(values)
        for key, values in sign_by_visit.items() if values
    }

    aggregate = {}
    for (arm, proj), bucket in sorted(arm_data.items()):
        visits = bucket["visits"]
        stable_visits = [v for v in visits if v["stable"]]
        ratios = [v["ratio"] for v in stable_visits if v["ratio"] is not None]
        p10_ratios = [
            v["ratio_p10"] for v in stable_visits if v["ratio_p10"] is not None
        ]
        signs = [
            sign_by_key[(arm, v["visit"], proj)]
            for v in stable_visits
            if (arm, v["visit"], proj) in sign_by_key
        ]
        aggregate[arm] = {
            "proj": proj,
            "n": len(visits),
            "n_stable": len(stable_visits),
            "n_diff": sum(1 for v in visits if not v["exact"]),
            "exact_all": all(bool(v["exact"]) for v in visits),
            "median_ratio": round(statistics.median(ratios), 4) if ratios else None,
            "median_ratio_p10": (
                round(statistics.median(p10_ratios), 4) if p10_ratios else None
            ),
            "median_us": (
                round(statistics.median([v["us"] for v in stable_visits]), 3)
                if stable_visits else None
            ),
            "n_wins": sum(1 for v in stable_visits if v["win"]),
            "n_robust_wins": sum(1 for v in stable_visits if v["robust_win"]),
            "sign_frac": round(sum(signs) / len(signs), 4) if signs else None,
            "visits": visits,
        }
    return aggregate, unstable


def build_values(config, args):
    return {
        "batch": args.batch,
        "visit_file": args.visit_file,
        "proj": args.proj,
        "base": args.base or config.get("base_arm", "base"),
        "cands": args.cands or ",".join(config.get("candidate_arms", [])),
        "reps": str(args.reps),
        "warmup": str(args.warmup),
    }


def invoke_probe(config, args):
    values = build_values(config, args)
    executable = config["probe_exe"].format(**values)
    if not os.path.exists(executable):
        raise SystemExit(
            "probe executable not found: %s (build it first, or use --replay)" % executable
        )
    command = [executable]
    command.extend(str(item).format(**values) for item in config["probe_args"])
    timeout = config.get("thresholds", {}).get("timeout_s", 900)
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise SystemExit("cannot start probe: %s" % exc) from exc
    except subprocess.TimeoutExpired as exc:
        raise SystemExit("probe timed out after %s s" % timeout) from exc
    if result.returncode != 0:
        if result.stderr:
            sys.stderr.write(result.stderr)
        raise SystemExit("probe exited with code %s" % result.returncode)
    return result.stdout, result.returncode


def classify_noise(thresholds, preempt):
    if preempt is None:
        return None
    if preempt > thresholds.get("preempt_pause", 0.20):
        return "PAUSE"
    if preempt > thresholds.get("preempt_noisy", 0.10):
        return "NOISY"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Execute a MInfer probe and aggregate its ABBA measurements"
    )
    parser.add_argument("--config", required=True, help="path to probe JSON config")
    parser.add_argument("--batch", default="default")
    parser.add_argument("--visit-file", default="")
    parser.add_argument("--proj", required=True)
    parser.add_argument("--stage", choices=["fast", "slow"], default="fast")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--base", default=None)
    parser.add_argument("--cands", default=None)
    parser.add_argument("--out", required=True, help="aggregate JSON output path")
    parser.add_argument(
        "--replay", default=None,
        help="parse an existing probe stdout file instead of executing the probe",
    )
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    if args.replay:
        with open(args.replay, "r", encoding="utf-8") as handle:
            output = handle.read()
        returncode = 0
    else:
        output, returncode = invoke_probe(config, args)

    measurements, pairs, summary = parse_output(config, output)
    if not measurements:
        tail = output[-2000:]
        if tail:
            sys.stderr.write(tail + ("\n" if not tail.endswith("\n") else ""))
        raise SystemExit("no KI measurement lines matched the configured protocol regexes")

    thresholds = config.get("thresholds", {})
    aggregate, unstable = summarize(
        measurements, pairs, thresholds.get("stable_tol_p10", 0.02)
    )
    noise = classify_noise(thresholds, summary.get("preempt_frac"))
    values = build_values(config, args)

    document = {
        "meta": {
            "batch": args.batch,
            "proj": args.proj,
            "stage": args.stage,
            "visit_file": args.visit_file,
            "reps": args.reps,
            "warmup": args.warmup,
            "base": values["base"],
            "cands": values["cands"],
            "returncode": returncode,
        },
        "summary": summary,
        "noise": noise,
        "unstable": unstable,
        "agg": aggregate,
    }

    destination = os.path.abspath(args.out)
    parent = os.path.dirname(destination)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2)

    print(
        "wrote %s (%d arms, %d rows, noise=%s)"
        % (args.out, len(aggregate), len(measurements), noise or "ok")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
