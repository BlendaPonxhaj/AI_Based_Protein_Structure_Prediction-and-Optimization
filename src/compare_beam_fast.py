
"""Compare original B&B with optimized B&B."""

import argparse
import csv
import random

from pathlib import Path
from statistics import mean

from src.algorithms.beam_branch_bound import run as baseline
from src.algorithms.beam_bound_fast import run as optimized
from src.validation import is_valid
from src.energy import energy


def compare(
    repeats=3,
    seconds=0.6,
    per_length=2,
    seed=6071,
    tag="quick",
    lengths=(30, 40, 50, 60, 80)
):
    if repeats < 1 or seconds <= 0 or per_length < 1:
        raise ValueError("Invalid experiment configuration")

    rng = random.Random(seed)
    cases = []

    for n in lengths:
        for j in range(per_length):
            ph = (0.30, 0.50, 0.70)[j % 3]

            seq = "".join(
                "H" if rng.random() < ph else "P"
                for _ in range(n)
            )

            cases.append((f"n{n}_{j+1}", seq))

    out = (
        Path("results/optimized")
        / f"beam_fast_{tag}"
    )
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    wins = ties = losses = 0

    for case_idx, (name, seq) in enumerate(cases):
        case_results = {
            "Original": [],
            "Optimized": []
        }

        for trial in range(repeats):
            run_seed = 33000 + case_idx * 100 + trial

            methods = [
                ("Original", baseline),
                ("Optimized", optimized)
            ]

            if (case_idx + trial) % 2:
                methods.reverse()

            for label, algorithm in methods:
                result = algorithm(
                    seq,
                    seed=run_seed,
                    beam_width=300,
                    restarts=1000,
                    time_budget_s=seconds,
                    warm_start=True,
                    bound_weight=0.07
                )

                if (
                    not is_valid(result.protein)
                    or energy(result.protein) != result.energy
                ):
                    raise AssertionError(
                        f"Invalid structure: {name}/{label}"
                    )

                case_results[label].append(result)

                bound = result.upper_bound_contacts

                rows.append({
                    "case": name,
                    "sequence": seq,
                    "length": len(seq),
                    "trial": trial,
                    "algorithm": label,
                    "energy": result.energy,
                    "contacts": -result.energy,
                    "upper_bound": bound,
                    "achieved_pct": (
                        100 * -result.energy / bound
                        if bound else 100.0
                    ),
                    "seconds": round(result.seconds, 6),
                    "overrun": int(
                        result.seconds > seconds * 1.05
                    ),
                    "completed_restarts": result.completed_restarts,
                    "generated": result.generated
                })

        orig = mean(
            -r.energy
            for r in case_results["Original"]
        )
        fast = mean(
            -r.energy
            for r in case_results["Optimized"]
        )

        delta = fast - orig

        wins += delta > 0
        ties += delta == 0
        losses += delta < 0

        print(
            f"{name:6s} baseline={orig:6.2f} "
            f"fast={fast:6.2f} gain={delta:+.2f}",
            flush=True
        )

        with (out / "detailed.csv").open(
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    for label in ("Original", "Optimized"):
        subset = [
            r for r in rows
            if r["algorithm"] == label
        ]

        print(
            f'{label}: '
            f'mean_contacts={mean(r["contacts"] for r in subset):.3f} '
            f'mean_upper_bound_pct={mean(r["achieved_pct"] for r in subset):.2f}% '
            f'mean_time={mean(r["seconds"] for r in subset):.3f}s '
            f'overruns={sum(r["overrun"] for r in subset)}/{len(subset)}'
        )

    print(
        f"Optimized vs original: "
        f"{wins} wins / {ties} ties / {losses} losses"
    )
    print("CSV:", out / "detailed.csv")

    return rows, (wins, ties, losses)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seconds", type=float, default=0.6)
    p.add_argument("--per-length", type=int, default=2)
    p.add_argument("--seed", type=int, default=6071)
    p.add_argument("--tag", default="quick")

    args = p.parse_args()

    compare(
        args.repeats,
        args.seconds,
        args.per_length,
        args.seed,
        args.tag
    )
