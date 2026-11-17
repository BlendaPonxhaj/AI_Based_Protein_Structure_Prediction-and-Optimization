
"""Compare fixed-width Fast against adaptive-width Fast."""

import argparse
import csv
import random

from pathlib import Path
from statistics import mean

from src.algorithms.beam_bound_fast import run as fixed_run
from src.algorithms.beam_bound_adaptive_fast import (
    run as adaptive_run,
)
from src.energy import energy
from src.validation import is_valid


def cases(per_length=2, cohort_seed=7081):
    rng = random.Random(cohort_seed)

    for n in (30, 40, 50, 60, 80):
        for j in range(per_length):

            density = (0.30, 0.50, 0.70)[j % 3]

            seq = "".join(
                "H" if rng.random() < density else "P"
                for _ in range(n)
            )

            yield f"n{n}_{j + 1}", seq


def save_csv(path, records):
    if not records:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


def compare(
    per_length=2,
    repeats=2,
    seconds=0.4,
    cohort_seed=7081,
    patience=1,
    tag="quick",
    base_width=300
):
    if (
        per_length < 1
        or repeats < 1
        or seconds <= 0
        or base_width < 1
    ):
        raise ValueError("Invalid benchmark settings")

    out = (
        Path("results/optimized")
        / f"adaptive_fast_{tag}"
    )

    records = []
    summary = []

    for case_no, (case, seq) in enumerate(
        cases(per_length, cohort_seed)
    ):

        paired = {
            "Fast": [],
            "Adaptive": []
        }

        for trial in range(repeats):
            run_seed = 51000 + 1000 * case_no + trial

            order = [
                ("Fast", fixed_run),
                ("Adaptive", adaptive_run)
            ]

            if (case_no + trial) % 2:
                order.reverse()

            for label, method in order:

                options = dict(
                    sequence=seq,
                    seed=run_seed,
                    beam_width=base_width,
                    restarts=1000,
                    time_budget_s=seconds,
                    warm_start=True,
                    bound_weight=0.07
                )

                if label == "Adaptive":
                    result = method(
                        **options,
                        patience=patience
                    )
                    widths = result.widths_attempted

                else:
                    result = method(**options)
                    widths = ()

                if (
                    not is_valid(result.protein)
                    or energy(result.protein) != result.energy
                ):
                    raise AssertionError(
                        f"Invalid fold: {case}/{label}"
                    )

                contacts = -result.energy
                bound = result.upper_bound_contacts

                row = {
                    "case": case,
                    "sequence": seq,
                    "length": len(seq),
                    "seed": run_seed,
                    "algorithm": label,
                    "contacts": contacts,
                    "energy": result.energy,
                    "upper_bound": bound,
                    "achieved_pct": (
                        round(
                            100 * contacts / bound, 4
                        )
                        if bound else 100.0
                    ),
                    "seconds": round(
                        result.seconds, 6
                    ),
                    "overrun": int(
                        result.seconds > 1.05 * seconds
                    ),
                    "generated": result.generated,
                    "search_restarts": (
                        len(widths)
                        if label == "Adaptive" else ""
                    ),
                    "width_attempts": str(widths)
                }

                records.append(row)
                paired[label].append(row)

        original = mean(
            x["contacts"]
            for x in paired["Fast"]
        )

        adaptive = mean(
            x["contacts"]
            for x in paired["Adaptive"]
        )

        summary.append({
            "case": case,
            "length": len(seq),
            "fast_mean": round(original, 4),
            "adaptive_mean": round(adaptive, 4),
            "delta": round(adaptive - original, 4)
        })

        print(
            f"{case:8} "
            f"Fast={original:6.2f} "
            f"Adaptive={adaptive:6.2f} "
            f"gain={adaptive-original:+.2f}",
            flush=True
        )

        save_csv(out / "detailed.csv", records)
        save_csv(out / "by_case.csv", summary)

    wins = sum(r["delta"] > 0 for r in summary)
    ties = sum(r["delta"] == 0 for r in summary)
    losses = sum(r["delta"] < 0 for r in summary)

    print(
        f"\nAdaptive vs Fast: "
        f"{wins} wins / {ties} ties / {losses} losses"
    )

    for label in ("Fast", "Adaptive"):
        group = [
            r for r in records
            if r["algorithm"] == label
        ]

        print(
            f'{label}: '
            f'upper_bound='
            f'{mean(r["achieved_pct"] for r in group):.2f}% '
            f'mean_time='
            f'{mean(r["seconds"] for r in group):.3f}s '
            f'overruns='
            f'{sum(r["overrun"] for r in group)}/{len(group)}'
        )

    print("CSV:", out / "detailed.csv")

    return records, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--per-length", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=0.4)
    ap.add_argument("--cohort-seed", type=int, default=7081)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--tag", default="quick")
    ap.add_argument("--width", type=int, default=300)

    a = ap.parse_args()

    compare(
        a.per_length,
        a.repeats,
        a.seconds,
        a.cohort_seed,
        a.patience,
        a.tag,
        a.width
    )
