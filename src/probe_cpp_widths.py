
"""Test different Beam widths on the saved N=80 holdout cases.

Each width receives a separate time budget.
This is a diagnostic, NOT one combined 2-second algorithm.
"""

import argparse
import csv
import random
import subprocess
import sys
import time

from pathlib import Path
from statistics import mean

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


SOURCE = Path(
    "results/optimized/cpp_sparse_n80_holdout/detailed.csv"
)

BINARY = Path(__file__).resolve().parent / "native" / (
    "beam_hp_sparse.exe"
    if sys.platform == "win32"
    else "beam_hp_sparse"
)


def load_cases():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing: {SOURCE}")

    cases = {}

    with SOURCE.open(
        newline="", encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            if row["algorithm"] == "Sparse":
                case = row["case"]
                sequence = row["sequence"]

                if (
                    case in cases
                    and cases[case] != sequence
                ):
                    raise AssertionError(
                        f"Conflicting sequence: {case}"
                    )

                cases[case] = sequence

    if not cases:
        raise ValueError("No Sparse cases found")

    return sorted(cases.items())


def run_cpp(sequence, seed, width, seconds):
    # Leave a little time for starting the C++ process.
    native_budget = seconds - min(
        0.10, seconds * 0.08
    )

    command = [
        str(BINARY),
        sequence,
        str(seed),
        str(width),
        str(native_budget),
        "1000"
    ]

    started = time.perf_counter()

    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
        timeout=seconds + 1.0
    )

    wall = time.perf_counter() - started

    lines = process.stdout.strip().splitlines()

    if (
        len(lines) != 2
        or not lines[0].startswith("RESULT ")
        or not lines[1].startswith("COORDS ")
    ):
        raise RuntimeError(
            f"Unexpected C++ output: {process.stdout!r}"
        )

    fields = lines[0].split()[1:]

    if len(fields) != 14:
        raise RuntimeError(
            "Incorrect number of C++ statistics"
        )

    result_energy = int(fields[0])
    upper_bound = int(fields[1])

    coordinates = tuple(
        tuple(map(int, point.split(",")))
        for point in lines[1].split()[1:]
    )

    protein = Protein(sequence, coordinates)

    if (
        not is_valid(protein)
        or energy(protein) != result_energy
    ):
        raise AssertionError(
            "Invalid C++ protein structure"
        )

    if (
        upper_bound != contact_upper_bound(sequence)
        or -result_energy > upper_bound
    ):
        raise AssertionError(
            "Incorrect upper bound"
        )

    contacts = -result_energy

    return {
        "contacts": contacts,
        "upper_bound": upper_bound,
        "gap": upper_bound - contacts,
        "achieved_pct": (
            round(100 * contacts / upper_bound, 5)
            if upper_bound else 100.0
        ),
        "wall_seconds": round(wall, 5),
        "overrun": int(wall > seconds * 1.05),
        "generated": int(fields[7])
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--widths", default="150,300,500,800"
    )
    parser.add_argument(
        "--repeats", type=int, default=2
    )
    parser.add_argument(
        "--seconds", type=float, default=0.7
    )
    parser.add_argument(
        "--seed", type=int, default=9611
    )
    parser.add_argument(
        "--tag", default="quick"
    )

    args = parser.parse_args()

    widths = list(dict.fromkeys(
        int(w.strip())
        for w in args.widths.split(",")
    ))

    if (
        not widths
        or 300 not in widths
        or any(w < 1 or w > 20000 for w in widths)
    ):
        parser.error(
            "Widths must include 300 and be positive"
        )

    if args.repeats < 1 or args.seconds <= 0.12:
        parser.error("Invalid time or repetitions")

    if not BINARY.is_file():
        parser.error(
            f"Missing C++ executable: {BINARY}"
        )

    cases = load_cases()

    outdir = (
        Path("results/optimized")
        / f"width_probe_{args.tag}"
    )

    outdir.mkdir(parents=True, exist_ok=True)

    rows = []

    for case_index, (case, sequence) in enumerate(cases):

        for repeat in range(args.repeats):
            seed = args.seed + case_index * 100 + repeat

            order = widths[:]
            random.Random(seed).shuffle(order)

            for width in order:
                result = run_cpp(
                    sequence,
                    seed,
                    width,
                    args.seconds
                )

                rows.append({
                    "case": case,
                    "sequence": sequence,
                    "seed": seed,
                    "width": width,
                    **result
                })

        results_text = []

        for width in widths:
            values = [
                r["contacts"]
                for r in rows
                if r["case"] == case
                and r["width"] == width
            ]

            results_text.append(
                f"w{width}={mean(values):.2f}"
            )

        print(
            case,
            f"UB={contact_upper_bound(sequence)}",
            " ".join(results_text),
            flush=True
        )

        with (outdir / "detailed.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    baseline = {
        case: mean(
            r["contacts"]
            for r in rows
            if r["case"] == case and r["width"] == 300
        )
        for case, _ in cases
    }

    print("\nFINAL WIDTH COMPARISON")

    for width in widths:
        subset = [
            r for r in rows
            if r["width"] == width
        ]

        gains = [
            mean(
                r["contacts"]
                for r in subset
                if r["case"] == case
            ) - baseline[case]
            for case, _ in cases
        ]

        wins = sum(g > 0 for g in gains)
        ties = sum(g == 0 for g in gains)
        losses = sum(g < 0 for g in gains)

        print(
            f"Width={width:4} "
            f"Upper={mean(r['achieved_pct'] for r in subset):.2f}% "
            f"Gap={mean(r['gap'] for r in subset):.2f} "
            f"Time={mean(r['wall_seconds'] for r in subset):.3f}s "
            f"Overruns={sum(r['overrun'] for r in subset)}/{len(subset)} "
            f"Generated={mean(r['generated'] for r in subset):.0f} "
            f"W/T/L={wins}/{ties}/{losses}"
        )

    print("Saved:", outdir / "detailed.csv")
    print(
        "Each width was tested separately. "
        "Their best results cannot be combined "
        "as one 2-second execution."
    )


if __name__ == "__main__":
    main()
