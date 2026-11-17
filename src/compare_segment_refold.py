
"""Compare Beam+B&B against B&B + Segment Refolding."""

import argparse
import csv
import random
from pathlib import Path
from statistics import mean

from src.algorithms.beam_branch_bound import run as baseline
from src.algorithms.segment_refold import run as refold
from src.energy import energy
from src.validation import is_valid


def make_cases(per_length=2, seed=3031):
    rng = random.Random(seed)
    cases = []

    for n in (30, 40, 50, 60, 80):
        for i in range(per_length):
            ph = (0.30, 0.50, 0.70)[i % 3]
            seq = "".join(
                "H" if rng.random() < ph else "P"
                for _ in range(n)
            )
            cases.append((f"n{n}_{i+1}", seq))

    return cases


def benchmark(
    per_length=2,
    repeats=3,
    seconds=1.0,
    fraction=0.70,
    tag="quick"
):
    if per_length < 1 or repeats < 1 or seconds <= 0:
        raise ValueError("Invalid benchmark parameters")

    cases = make_cases(per_length)
    rows = []
    wins = ties = losses = 0

    out = (
        Path("results/optimized")
        / f"segment_refold_{tag}"
        / "detailed.csv"
    )

    for idx, (case, seq) in enumerate(cases):
        results = {
            "B&B": [],
            "B&B+Refold": []
        }

        for trial in range(repeats):
            seed = 71700 + idx * 101 + trial
            order = ["B&B", "B&B+Refold"]

            if (idx + trial) % 2:
                order.reverse()

            for method in order:
                if method == "B&B":
                    r = baseline(
                        seq,
                        seed=seed,
                        beam_width=300,
                        restarts=1000,
                        time_budget_s=seconds,
                        bound_weight=0.07
                    )
                else:
                    r = refold(
                        seq,
                        seed=seed,
                        beam_width=300,
                        time_budget_s=seconds,
                        baseline_fraction=fraction
                    )

                assert is_valid(r.protein)
                assert energy(r.protein) == r.energy

                results[method].append(-r.energy)

                rows.append({
                    "case": case,
                    "length": len(seq),
                    "sequence": seq,
                    "seed": seed,
                    "method": method,
                    "energy": r.energy,
                    "contacts": -r.energy,
                    "upper_bound": r.upper_bound_contacts,
                    "time_seconds": round(r.seconds, 5),
                    "overrun": int(
                        r.seconds > seconds * 1.05
                    ),
                    "improvements": (
                        r.improvements
                        if method != "B&B" else ""
                    ),
                    "windows": (
                        r.windows
                        if method != "B&B" else ""
                    )
                })

        base_mean = mean(results["B&B"])
        refold_mean = mean(results["B&B+Refold"])
        delta = refold_mean - base_mean

        wins += delta > 0
        ties += delta == 0
        losses += delta < 0

        print(
            f"{case:8} "
            f"B&B={base_mean:6.2f} "
            f"Refold={refold_mean:6.2f} "
            f"gain={delta:+.2f}",
            flush=True
        )

        out.parent.mkdir(parents=True, exist_ok=True)

        with out.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    print(
        f"\nRefold vs B&B: "
        f"{wins} wins / {ties} ties / {losses} losses"
    )

    print("CSV:", out)

    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--per-length", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--fraction", type=float, default=0.70)
    p.add_argument("--tag", default="quick")

    args = p.parse_args()

    benchmark(
        args.per_length,
        args.repeats,
        args.seconds,
        args.fraction,
        args.tag
    )
