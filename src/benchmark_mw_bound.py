
import argparse
import csv

from pathlib import Path
from statistics import mean, stdev

from src.algorithms.ahpfo import run
from src.benchmark_literature import CASES
from src.minwalk_bound import minwalk_upper_bound


METHODS = (
    "AHPFO",
    "AHPFO_MW_BOUND"
)

OUTPUT = Path(
    "results/optimized/minwalk_bound_comparison"
)


def write_csv(path, rows):

    with path.open(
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


def benchmark(seconds, repeats, width):

    rows = []

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, length, reference, sequence in CASES:

        print(f"\n{name} | Length: {length}")

        for seed in range(1, repeats + 1):

            # Alternate execution order to reduce
            # systematic timing bias.

            methods = (
                METHODS if seed % 2
                else METHODS[::-1]
            )

            for method in methods:

                result = run(
                    sequence=sequence,
                    seed=seed,
                    beam_width=width,
                    seconds=seconds,
                    algorithm=method
                )

                rows.append({
                    "case": name,
                    "length": length,
                    "algorithm": method,
                    "seed": seed,

                    "reference_contacts": reference,

                    "contacts": result.contacts,
                    "energy": result.energy,

                    "parity_upper": result.upper_bound,

                    "minwalk_upper": minwalk_upper_bound(
                        sequence
                    ),

                    "certified_upper": result.certified_upper,

                    "certified_gap": result.certified_gap,

                    "reference_ratio": (
                        100 * result.contacts / reference
                    ),

                    "certified_ratio": (
                        100 * result.contacts
                        / result.certified_upper
                        if result.certified_upper
                        else 100.0
                    ),

                    "optimal": result.optimal,

                    "exact_nodes": result.exact_nodes,

                    "wall_seconds": result.wall_seconds,

                    "peak_ram_mib": result.peak_ram_mib
                })

                print(
                    f"{method:16} "
                    f"seed={seed:2} "
                    f"E={result.energy:5.1f} "
                    f"UB={result.certified_upper:3} "
                    f"gap={result.certified_gap:2} "
                    f"time={result.wall_seconds:.4f}s"
                )

    # ==========================================
    # Save detailed results
    # ==========================================

    write_csv(
        OUTPUT / "detailed.csv",
        rows
    )

    # ==========================================
    # Calculate algorithm summaries
    # ==========================================

    summary = []

    for method in METHODS:

        group = [
            row for row in rows
            if row["algorithm"] == method
        ]

        contacts = [
            row["contacts"]
            for row in group
        ]

        memory = [
            row["peak_ram_mib"]
            for row in group
            if row["peak_ram_mib"] is not None
        ]

        summary.append({

            "algorithm": method,

            "runs": len(group),

            "mean_contacts": mean(contacts),

            "std_contacts": (
                stdev(contacts)
                if len(contacts) > 1
                else 0
            ),

            "mean_reference_ratio": mean(
                row["reference_ratio"]
                for row in group
            ),

            "mean_certified_ratio": mean(
                row["certified_ratio"]
                for row in group
            ),

            "mean_certified_gap": mean(
                row["certified_gap"]
                for row in group
            ),

            "optimal_count": sum(
                row["optimal"]
                for row in group
            ),

            "reference_hits": sum(
                row["contacts"]
                >= row["reference_contacts"]
                for row in group
            ),

            "mean_exact_nodes": mean(
                row["exact_nodes"]
                for row in group
            ),

            "mean_runtime": mean(
                row["wall_seconds"]
                for row in group
            ),

            "mean_peak_ram": (
                mean(memory)
                if memory
                else None
            )
        })

    # ==========================================
    # Save summary results
    # ==========================================

    write_csv(
        OUTPUT / "summary.csv",
        summary
    )

    # ==========================================
    # Print final results
    # ==========================================

    print("\nFINAL RESULTS")

    for row in summary:

        print()

        for key, value in row.items():
            print(f"{key}: {value}")

    print(
        f"\nResults saved in: {OUTPUT}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5
    )

    parser.add_argument(
        "--width",
        type=int,
        default=300
    )

    args = parser.parse_args()

    if args.repeats < 1:
        parser.error(
            "--repeats must be positive"
        )

    if not 0 < args.seconds <= 600:
        parser.error(
            "--seconds must be between 0 and 600 "
            "(exclusive of 0)"
        )

    if not 1 <= args.width <= 20000:
        parser.error(
            "--width must be between 1 and 20000"
        )

    benchmark(
        seconds=args.seconds,
        repeats=args.repeats,
        width=args.width
    )
