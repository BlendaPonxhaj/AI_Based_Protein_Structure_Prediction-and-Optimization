
"""Compare Python Fast against compiled C++ Beam+B&B."""

import argparse
import csv
import random
import time

from pathlib import Path
from statistics import mean

from src.algorithms.beam_bound_fast import (
    run as python_fast
)

from src.algorithms.beam_cpp import (
    run as cpp_run
)

from src.energy import energy
from src.validation import is_valid


def compare(
    repeats=2,
    seconds=0.4,
    per_length=2,
    seed=9127,
    tag="quick"
):
    if repeats < 1 or per_length < 1 or seconds <= 0:
        raise ValueError("Invalid settings")

    rng = random.Random(seed)
    cases = []

    for n in (20, 30, 40, 50, 60, 80):
        for j in range(per_length):
            ph = (0.3, 0.5, 0.7)[j % 3]

            seq = "".join(
                "H" if rng.random() < ph else "P"
                for _ in range(n)
            )

            cases.append((f"n{n}_{j+1}", seq))

    rows = []
    wins = ties = losses = 0

    out = (
        Path("results/optimized")
        / f"cpp_fast_{tag}"
        / "detailed.csv"
    )

    out.parent.mkdir(parents=True, exist_ok=True)

    for case_idx, (case, seq) in enumerate(cases):
        case_results = {
            "PythonFast": [],
            "Cpp": []
        }

        for trial in range(repeats):
            run_seed = 80000 + case_idx * 1000 + trial

            methods = [
                ("PythonFast", python_fast),
                ("Cpp", cpp_run)
            ]

            if (case_idx + trial) % 2:
                methods.reverse()

            for label, runner in methods:
                started = time.perf_counter()

                r = runner(
                    seq,
                    seed=run_seed,
                    beam_width=300,
                    restarts=1000,
                    time_budget_s=seconds
                )

                wall = time.perf_counter() - started

                if (
                    not is_valid(r.protein)
                    or energy(r.protein) != r.energy
                ):
                    raise AssertionError(
                        f"Invalid result: {case}/{label}"
                    )

                if -r.energy > r.upper_bound_contacts:
                    raise AssertionError(
                        f"Upper bound violated: {case}"
                    )

                row = {
                    "case": case,
                    "sequence": seq,
                    "length": len(seq),
                    "trial": trial,
                    "seed": run_seed,
                    "algorithm": label,
                    "contacts": -r.energy,
                    "upper_bound": r.upper_bound_contacts,
                    "achieved_pct": (
                        round(
                            100 * (-r.energy)
                            / r.upper_bound_contacts,
                            4
                        )
                        if r.upper_bound_contacts
                        else 100.0
                    ),
                    "algorithm_seconds": round(
                        r.seconds, 6
                    ),
                    "wall_seconds": round(
                        wall, 6
                    ),
                    "wall_overrun": int(
                        wall > 1.05 * seconds
                    ),
                    "generated": r.generated,
                    "bound_pruned": r.bound_pruned
                }

                rows.append(row)
                case_results[label].append(row)

        baseline = mean(
            r["contacts"]
            for r in case_results["PythonFast"]
        )

        cpp = mean(
            r["contacts"]
            for r in case_results["Cpp"]
        )

        wins += cpp > baseline
        ties += cpp == baseline
        losses += cpp < baseline

        print(
            f"{case:7} "
            f"Python={baseline:6.2f} "
            f"C++={cpp:6.2f} "
            f"gain={cpp-baseline:+.2f}",
            flush=True
        )

        with out.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    print(
        f"\nC++ vs Python: "
        f"{wins} wins / "
        f"{ties} ties / "
        f"{losses} losses"
    )

    for label in ("PythonFast", "Cpp"):
        subset = [
            r for r in rows
            if r["algorithm"] == label
        ]

        print(
            f"{label}: "
            f"upper_bound="
            f"{mean(r['achieved_pct'] for r in subset):.2f}% "
            f"wall_time="
            f"{mean(r['wall_seconds'] for r in subset):.3f}s "
            f"overruns="
            f"{sum(r['wall_overrun'] for r in subset)}/{len(subset)}"
        )

    print("Saved:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=0.4)
    parser.add_argument("--per-length", type=int, default=2)
    parser.add_argument("--seed", type=int, default=9127)
    parser.add_argument("--tag", default="quick")

    args = parser.parse_args()

    compare(
        args.repeats,
        args.seconds,
        args.per_length,
        args.seed,
        args.tag
    )
