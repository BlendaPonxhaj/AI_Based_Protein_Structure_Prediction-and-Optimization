
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.algorithms.ahpfo import run
from experiments.benchmark_mw_final import (
    generate_cases,
    write_csv
)
from src.minwalk_bound import minwalk_upper_bound


METHODS = (
    "BEAM",
    "EXACT",
    "REMC",
    "AHPFO_MW_CORE"
)

SELECTED = {
    "S1-1",
    "S1-4",
    "S1-8",
    "S1-10",
    "N20_H50",
    "N60_H50",
    "N100_H50",
    "N200_H50"
}


def benchmark(seconds, repeats, width, full=False):

    output = (
        Path("results/optimized/final_components")
        / (
            f"{seconds:g}s_{repeats}seeds_w{width}_"
            f"{'all' if full else 'selected'}"
        )
    )

    cases = [
        c for c in generate_cases()
        if full or c[1] in SELECTED
    ]

    rows = []
    traces = []

    for cohort, name, sequence, reference in cases:

        fig, ax = plt.subplots(figsize=(9, 5))

        for seed in range(1, repeats + 1):

            methods = (
                METHODS
                if seed % 2
                else METHODS[::-1]
            )

            for method in methods:

                result = run(
                    sequence=sequence,
                    algorithm=method,
                    seed=seed,
                    seconds=seconds,
                    beam_width=width
                )

                metadata = {
                    "cohort": cohort,
                    "case": name,
                    "length": len(sequence),
                    "algorithm": method,
                    "seed": seed
                }

                row = {
                    **metadata,

                    "contacts": result.contacts,
                    "energy": result.energy,

                    "common_upper":
                        minwalk_upper_bound(sequence),

                    "certified_upper":
                        result.certified_upper,

                    "optimal": int(result.optimal),

                    "wall_seconds":
                        result.wall_seconds,

                    "peak_ram_mib":
                        result.peak_ram_mib,

                    "time_to_best":
                        result.time_to_best
                }

                phases = (
                    ("beam", result.beam_stats),
                    ("anchor", result.anchor_stats),
                    ("exact", result.exact_stats),
                    ("remc", result.remc_stats)
                )

                for phase, stats in phases:

                    row.update({
                        f"{phase}_{key}": value
                        for key, value in stats.items()
                    })

                rows.append(row)

                traces.extend(
                    {**metadata, **point}
                    for point in result.convergence
                )

                if seed == 1:

                    ax.step(
                        [
                            p["seconds"]
                            for p in result.convergence
                        ],
                        [
                            p["energy"]
                            for p in result.convergence
                        ],
                        where="post",
                        label=method
                    )

                print(
                    name,
                    method,
                    seed,
                    result.energy,
                    flush=True
                )

        write_csv(
            output / "detailed.csv",
            rows
        )

        write_csv(
            output / "convergence.csv",
            traces
        )

        ax.set(
            xlabel="Native time (s)",
            ylabel="Best energy",
            title=f"Convergence — {name} (seed 1)"
        )

        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            output / f"convergence_{name}.png",
            dpi=150
        )

        plt.close(fig)

    print("Saved:", output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--width",
        type=int,
        default=300
    )

    parser.add_argument(
        "--full",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        not 0 < args.seconds <= 600
        or args.repeats < 1
        or not 1 <= args.width <= 20000
    ):
        parser.error("Invalid benchmark arguments")

    benchmark(
        args.seconds,
        args.repeats,
        args.width,
        args.full
    )


if __name__ == "__main__":
    main()
