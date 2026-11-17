
"""Compare Fast and Fast+MINWALK on sequences with tighter bounds."""

import argparse
import csv
import random
from pathlib import Path
from statistics import mean

from src.algorithms.beam_bound_fast import run as fast_run
from src.algorithms.beam_bound_fast_minwalk import run as minwalk_run
from src.algorithms.beam_search import contact_upper_bound
from src.minwalk_bound import minwalk_upper_bound
from src.energy import energy
from src.validation import is_valid


def make_cases(seed, per_length):
    rng = random.Random(seed)

    for n in (20, 30, 40, 50, 60, 80):
        for j in range(per_length):
            density = (0.30, 0.50, 0.70)[j % 3]
            sequence = "".join(
                "H" if rng.random() < density else "P"
                for _ in range(n)
            )
            yield f"n{n}_{j + 1}", sequence


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--per-length", type=int, default=6)
    p.add_argument("--cohort-seed", type=int, default=2051)
    p.add_argument("--tag", default="targeted")
    args = p.parse_args()

    if args.seconds <= 0 or args.repeats < 1 or args.per_length < 1:
        p.error("Invalid benchmark parameters")

    cases = []

    for case, seq in make_cases(
        args.cohort_seed,
        args.per_length
    ):
        original_bound = contact_upper_bound(seq)
        minwalk_bound = minwalk_upper_bound(seq)

        if minwalk_bound < original_bound:
            cases.append((
                case,
                seq,
                original_bound,
                minwalk_bound
            ))

    print(
        f"{len(cases)} sequences with a tighter MINWALK bound"
    )

    if not cases:
        print("Try a different --cohort-seed")
        return

    out = (
        Path("results/optimized")
        / f"minwalk_{args.tag}"
    )
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    deltas = []

    for idx, (case, seq, old_bound, new_bound) in enumerate(cases):

        results = {
            "Fast": [],
            "Fast+Bound": []
        }

        for repeat in range(args.repeats):
            seed = 90000 + idx * 1000 + repeat

            methods = [
                ("Fast", fast_run),
                ("Fast+Bound", minwalk_run)
            ]

            if (idx + repeat) % 2:
                methods.reverse()

            for label, method in methods:
                r = method(
                    seq,
                    seed=seed,
                    beam_width=300,
                    restarts=1000,
                    time_budget_s=args.seconds,
                    warm_start=True,
                    bound_weight=0.07
                )

                if (
                    not is_valid(r.protein)
                    or energy(r.protein) != r.energy
                ):
                    raise AssertionError(
                        f"Invalid fold: {case}/{label}"
                    )

                contacts = -r.energy

                if contacts > new_bound:
                    raise AssertionError(
                        f"Upper bound violated: {case}"
                    )

                results[label].append(contacts)

                rows.append({
                    "case": case,
                    "length": len(seq),
                    "sequence": seq,
                    "seed": seed,
                    "method": label,
                    "contacts": contacts,
                    "energy": r.energy,
                    "original_bound": old_bound,
                    "minwalk_bound": new_bound,
                    "pct_original_bound": (
                        round(100 * contacts / old_bound, 4)
                        if old_bound else 100.0
                    ),
                    "seconds": round(r.seconds, 6),
                    "overrun": int(
                        r.seconds > args.seconds * 1.05
                    ),
                    "generated": r.generated,
                    "bound_pruned": r.bound_pruned
                })

        base = mean(results["Fast"])
        improved = mean(results["Fast+Bound"])
        delta = improved - base

        deltas.append(delta)

        print(
            f"{case:7} bound={old_bound:2}->{new_bound:2} "
            f"Fast={base:5.2f} "
            f"Fast+Bound={improved:5.2f} "
            f"gain={delta:+.2f}",
            flush=True
        )

        with (out / "detailed.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    print(
        f"\nFast+Bound: "
        f"{sum(d > 0 for d in deltas)} wins / "
        f"{sum(d == 0 for d in deltas)} ties / "
        f"{sum(d < 0 for d in deltas)} losses"
    )

    for label in ("Fast", "Fast+Bound"):
        subset = [
            r for r in rows
            if r["method"] == label
        ]

        print(
            f"{label}: "
            f"upper_bound="
            f"{mean(r['pct_original_bound'] for r in subset):.2f}% "
            f"time="
            f"{mean(r['seconds'] for r in subset):.3f}s "
            f"overruns="
            f"{sum(r['overrun'] for r in subset)}/{len(subset)}"
        )

    print("Saved:", out / "detailed.csv")


if __name__ == "__main__":
    main()
