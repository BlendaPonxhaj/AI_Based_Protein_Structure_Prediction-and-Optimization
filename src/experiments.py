
import argparse
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data.sequences import SEQUENCES
from src.energy import energy
from src.validation import is_valid

from src.algorithms.genetic_algorithm import run as ga
from src.algorithms.simulated_annealing import run as sa
from src.ml.ml_guided_search import run as ml_search


TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")

ALGORITHMS = [
    "GA",
    "SA",
    "GA + Local Search",
    "ML-Guided Search",
    "Search Without ML"
]


def run_algorithm(name, sequence, seed):
    if name == "GA":
        return ga(
            sequence,
            seed=seed,
            population_size=35,
            generations=90
        )

    if name == "SA":
        return sa(
            sequence,
            seed=seed,
            steps=3184
        )

    if name == "GA + Local Search":
        return ga(
            sequence,
            seed=seed,
            population_size=35,
            generations=90,
            local_steps=100
        )

    if name == "ML-Guided Search":
        return ml_search(
            sequence,
            seed=seed,
            rounds=200,
            pool_size=12
        )
    if name == "Search Without ML":
        return ml_search(
            sequence,
            seed=seed,
            rounds=200,
            pool_size=12,
            top_k=3,
            exploration_rate=0.15,
            use_ml=False
        )

    raise ValueError(f"Unknown algorithm: {name}")


def run_experiments(repeats=3):
    if repeats < 1:
        raise ValueError("repeats must be positive")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for sequence in SEQUENCES:
        length = len(sequence)

        print(f"\nTesting protein length: {length}")

        for seed in range(repeats):
            for name in ALGORITHMS:
                tracemalloc.start()
                start = time.perf_counter()

                try:
                    best, history, evaluations = run_algorithm(
                        name, sequence, seed
                    )

                    elapsed = time.perf_counter() - start
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()

                if not is_valid(best):
                    raise RuntimeError("Invalid result")

                best_energy = energy(best)

                if best_energy != history[-1]:
                    raise RuntimeError("Energy mismatch")

                results.append({
                    "length": length,
                    "seed": seed,
                    "algorithm": name,
                    "energy": best_energy,
                    "seconds": elapsed,
                    "peak_kib": peak / 1024,
                    "evaluations": evaluations
                })

        print(f"Completed length {length}")

    df = pd.DataFrame(results)

    df.to_csv(
        TABLES_DIR / "benchmark_ml_detailed.csv",
        index=False
    )

    summary = (
        df.groupby(["length", "algorithm"])
        .agg(
            mean_energy=("energy", "mean"),
            std_energy=("energy", "std"),
            best_energy=("energy", "min"),
            mean_time=("seconds", "mean"),
            std_time=("seconds", "std"),
            mean_memory=("peak_kib", "mean"),
            mean_evaluations=("evaluations", "mean")
        )
        .reset_index()
    )

    summary.to_csv(
        TABLES_DIR / "benchmark_ml_summary.csv",
        index=False
    )

    create_plots(summary)

    print("\n=== FOUR-ALGORITHM COMPARISON ===")
    print(summary.round(3).to_string(index=False))

    return df, summary


def create_plots(summary):
    charts = [
        (
            "mean_energy",
            "Average Energy",
            "ml_energy_comparison.png"
        ),
        (
            "mean_time",
            "Average Execution Time (s)",
            "ml_time_comparison.png"
        ),
        (
            "mean_memory",
            "Average Peak Memory (KiB)",
            "ml_memory_comparison.png"
        ),
        (
            "mean_evaluations",
            "Exact Energy Evaluations",
            "ml_evaluations_comparison.png"
        )
    ]

    for column, ylabel, filename in charts:
        fig, ax = plt.subplots(figsize=(9, 5))

        for name, group in summary.groupby("algorithm"):
            group = group.sort_values("length")

            ax.plot(
                group["length"],
                group[column],
                marker="o",
                label=name
            )

        ax.set_xlabel("Protein Length")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " vs Protein Length")
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / filename,
            dpi=200
        )

        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    args = parser.parse_args()

    run_experiments(repeats=args.repeats)
