"""Offline checks for the MInfer probe scripts. No GPU or probe binary is needed."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.example.json"


def ki(visit, arm, us, exact=1, role="cand", p10=None, p90=None):
    p10 = us if p10 is None else p10
    p90 = us * 1.02 if p90 is None else p90
    return (
        "KI v={visit} L=0 P=gdn arm={arm} us={us:.3f} lo={lo:.3f} hi={hi:.3f} "
        "p10={p10:.3f} p90={p90:.3f} exact={exact} role={role}"
    ).format(
        visit=visit,
        arm=arm,
        us=us,
        lo=us * 0.98,
        hi=us * 1.02,
        p10=p10,
        p90=p90,
        exact=exact,
        role=role,
    )


def pair(visit, arm, baseline, candidate):
    return (
        "KI_PAIR v=%d L=0 P=gdn arm=%s b=%.3f c=%.3f"
        % (visit, arm, baseline, candidate)
    )


def execute(arguments):
    return subprocess.run(
        [sys.executable] + [str(x) for x in arguments],
        capture_output=True,
        text=True,
    )


def make_log(preempt=0.01):
    rows = []
    for visit in range(4):
        baseline = 10.0 + visit * 0.2
        rows.append(ki(visit, "base", baseline, role="base1"))
        rows.append(ki(visit, "base", baseline + 0.05, role="base2"))

        fast_value = baseline * 0.80
        rows.append(ki(visit, "winner", fast_value))
        rows.append(pair(visit, "winner", baseline, fast_value))

        small_gain = baseline * 0.99
        rows.append(ki(visit, "small_gain", small_gain, p10=small_gain, p90=baseline * 1.05))
        rows.append(pair(visit, "small_gain", baseline, small_gain))

        slower = baseline * 1.10
        rows.append(ki(visit, "slower", slower))
        rows.append(pair(visit, "slower", baseline, slower))

        changed = baseline * 0.78
        rows.append(ki(visit, "changed", changed, exact=0))
        rows.append(pair(visit, "changed", baseline, changed))

    rows.append(
        "#KISUM visits=4 measured=4 total_ms=120.0 preempt=%.4f" % preempt
    )
    return "\n".join(rows) + "\n"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        log = root / "probe.log"
        log.write_text(make_log(), encoding="utf-8")

        measured = root / "measured.json"
        result = execute([
            HERE / "measure.py",
            "--config", CONFIG,
            "--proj", "gdn",
            "--replay", log,
            "--out", measured,
        ])
        assert result.returncode == 0, result.stderr
        data = json.loads(measured.read_text(encoding="utf-8"))
        assert data["noise"] is None
        winner = data["agg"]["winner"]
        assert winner["exact_all"] is True
        assert winner["n_stable"] == 4
        assert winner["n_robust_wins"] == 4
        assert winner["median_ratio"] < 1.0
        assert abs(winner["sign_frac"] - 1.0) < 1e-9
        assert data["agg"]["changed"]["exact_all"] is False
        assert data["agg"]["small_gain"]["n_robust_wins"] == 0

        fast = execute([
            HERE / "screen.py", "--input", measured, "--stage", "fast"
        ])
        assert fast.returncode == 0, fast.stderr
        fast_report = json.loads(fast.stdout)
        kept = {entry["arm"] for entry in fast_report["keep"]}
        dropped = {entry["arm"]: entry["why"] for entry in fast_report["drop"]}
        assert "winner" in kept and "small_gain" in kept
        assert dropped["changed"] == "diff"
        assert dropped["slower"] == "slow"

        slow = execute([
            HERE / "screen.py", "--input", measured, "--stage", "slow"
        ])
        assert slow.returncode == 0, slow.stderr
        slow_report = json.loads(slow.stdout)
        assert {entry["arm"] for entry in slow_report["passed"]} == {"winner"}
        assert {entry["arm"] for entry in slow_report["leaning"]} == {"small_gain"}
        assert {entry["arm"] for entry in slow_report["failed"]} == {"changed", "slower"}

        relaxed = execute([
            HERE / "screen.py",
            "--input", measured,
            "--stage", "slow",
            "--allow-different-numerics",
        ])
        assert relaxed.returncode == 0, relaxed.stderr
        relaxed_report = json.loads(relaxed.stdout)
        changed = next(
            entry for entry in relaxed_report["passed"]
            if entry["arm"] == "changed"
        )
        assert changed["bitwise"] is False

        paused_log = root / "paused.log"
        paused_log.write_text(make_log(preempt=0.30), encoding="utf-8")
        paused_out = root / "paused.json"
        measured_paused = execute([
            HERE / "measure.py",
            "--config", CONFIG,
            "--proj", "gdn",
            "--replay", paused_log,
            "--out", paused_out,
        ])
        assert measured_paused.returncode == 0, measured_paused.stderr
        assert json.loads(paused_out.read_text(encoding="utf-8"))["noise"] == "PAUSE"

        blocked = execute([
            HERE / "screen.py", "--input", paused_out, "--stage", "fast"
        ])
        assert blocked.returncode == 2
        assert json.loads(blocked.stdout)["paused"] is True

    print("probe self-test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
