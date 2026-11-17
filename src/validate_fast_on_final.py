
"""Validate Fast using saved final benchmark sequences and seeds.

Runs only Fast. Reuses original Beam+B&B CSV results.
Supports resuming when --repeats is increased.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean

from src.algorithms.beam_bound_fast import run as fast_run
from src.energy import energy
from src.validation import is_valid

BASE = Path("results/optimized/benchmark_final")
OUT = Path("results/optimized/fast_on_final")

FIELDS = [
    "case", "length", "seed", "energy", "contacts",
    "upper_bound", "achieved_pct", "seconds", "overrun",
    "generated", "completed_restarts"
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()

    if args.repeats < 1 or args.seconds <= 0:
        parser.error("Invalid repeats or seconds")

    if not (BASE / "detailed.csv").exists():
        parser.error("Missing benchmark_final/detailed.csv")

    if not (BASE / "sequences.csv").exists():
        parser.error("Missing benchmark_final/sequences.csv")

    sequences = {
        r["case"]: r["sequence"]
        for r in read_csv(BASE / "sequences.csv")
    }

    baseline = {}

    for row in read_csv(BASE / "detailed.csv"):
        if row["algorithm"] == "Beam+B&B":
            baseline.setdefault(row["case"], []).append(row)

    if set(sequences) != set(baseline):
        parser.error("Sequence and baseline cases do not match")

    for case, rows in baseline.items():
        rows.sort(key=lambda r: int(r["seed"]))

        if len(rows) < args.repeats:
            parser.error(
                f"{case} has only {len(rows)} saved runs"
            )

    selected = [
        row
        for case in sequences
        for row in baseline[case][:args.repeats]
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "fast_detailed.csv"

    previous = (
        read_csv(destination)
        if destination.exists() else []
    )

    completed = {
        (r["case"], int(r["seed"])): r
        for r in previous
    }

    if not destination.exists():
        with destination.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            csv.DictWriter(
                f, fieldnames=FIELDS
            ).writeheader()

    for index, old in enumerate(selected, 1):
        case = old["case"]
        seed = int(old["seed"])
        key = (case, seed)

        if key in completed:
            continue

        sequence = sequences[case]

        result = fast_run(
            sequence,
            seed=seed,
            beam_width=300,
            restarts=1000,
            time_budget_s=args.seconds,
            warm_start=True,
            bound_weight=0.07
        )

        if (
            not is_valid(result.protein)
            or energy(result.protein) != result.energy
        ):
            raise AssertionError(f"Invalid: {case}/{seed}")

        bound = int(old["upper_bound"])

        if result.upper_bound_contacts != bound:
            raise AssertionError("Upper bound mismatch")

        contacts = -result.energy

        row = {
            "case": case,
            "length": len(sequence),
            "seed": seed,
            "energy": result.energy,
            "contacts": contacts,
            "upper_bound": bound,
            "achieved_pct": (
                round(100 * contacts / bound, 4)
                if bound else 100.0
            ),
            "seconds": round(result.seconds, 6),
            "overrun": int(
                result.seconds > args.seconds * 1.05
            ),
            "generated": result.generated,
            "completed_restarts": result.completed_restarts
        }

        with destination.open(
            "a", newline="", encoding="utf-8"
        ) as f:
            csv.DictWriter(
                f, fieldnames=FIELDS
            ).writerow(row)

        completed[key] = row

        print(
            f"[{index}/{len(selected)}] "
            f"{case} Fast={contacts}",
            flush=True
        )

    summary = []
    all_old = []
    all_fast = []

    for case in sequences:
        originals = baseline[case][:args.repeats]

        faster = [
            completed[(case, int(r["seed"]))]
            for r in originals
        ]

        old_mean = mean(
            int(r["contacts"]) for r in originals
        )

        fast_mean = mean(
            int(r["contacts"]) for r in faster
        )

        summary.append({
            "case": case,
            "length": len(sequences[case]),
            "baseline_contacts": round(old_mean, 4),
            "fast_contacts": round(fast_mean, 4),
            "gain": round(fast_mean - old_mean, 4)
        })

        all_old.extend(originals)
        all_fast.extend(faster)

    with (OUT / "by_case.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary[0])
        )
        writer.writeheader()
        writer.writerows(summary)

    wins = sum(r["gain"] > 0 for r in summary)
    ties = sum(r["gain"] == 0 for r in summary)
    losses = sum(r["gain"] < 0 for r in summary)

    print(
        f"\nFast vs original: "
        f"{wins} wins / {ties} ties / {losses} losses"
    )

    for label, rows in [
        ("Original", all_old),
        ("Fast", all_fast)
    ]:
        print(
            f"{label}: "
            f"upper_bound="
            f"{mean(float(r['achieved_pct']) for r in rows):.2f}% "
            f"time="
            f"{mean(float(r['seconds']) for r in rows):.3f}s "
            f"overruns="
            f"{sum(int(r['overrun']) for r in rows)}/{len(rows)}"
        )

    print("Results saved:", OUT)
    print(
        "Note: baseline timings are from an earlier run; "
        "machine load may differ."
    )


if __name__ == "__main__":
    main()
