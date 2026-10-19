
import argparse
import time
import tracemalloc
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from data.sequences import SEQUENCES
from src.energy import energy
from src.validation import is_valid

from src.algorithms.genetic_algorithm import run as ga
from src.algorithms.simulated_annealing import run as sa

from src.ml.ml_guided_search import (
    run as guided_search,
    load_model
)


TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")

MODEL_PATH = Path("results/energy_surrogate.joblib")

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
            population_size=30,
            generations=20
        )

    elif name == "SA":
        return sa(
            sequence,
            seed=seed,
            steps=629
        )

    elif name == "GA + Local Search":
        return ga(
            sequence,
            seed=seed,
            population_size=30,
            generations=17,
            local_steps=90
        )

    elif name == "ML-Guided Search":
        return guided_search(
            sequence,
            seed=seed,
            rounds=200,
            pool_size=12,
            top_k=3,
            exploration_rate=0.15,
            use_ml=True
        )

    elif name == "Search Without ML":
        return guided_search(
            sequence,
            seed=seed,
            rounds=200,
            pool_size=12,
            top_k=3,
            exploration_rate=0.15,
            use_ml=False
        )

    raise ValueError(f"Unknown algorithm: {name}")


def run_experiments(repeats=20):

    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Train the ML model before comparison."
        )

    # Load the ML model before timed experiments
    # so disk-loading cost does not affect the results.
    load_model(str(MODEL_PATH.resolve()))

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
                        name,
                        sequence,
                        seed
                    )

                    elapsed = (
                        time.perf_counter() - start
                    )

                    _, peak = (
                        tracemalloc.get_traced_memory()
                    )

                finally:
                    tracemalloc.stop()

                if not is_valid(best):
                    raise RuntimeError(
                        f"Invalid protein: {name}"
                    )

                best_energy = energy(best)

                if best_energy != history[-1]:
                    raise RuntimeError(
                        f"Energy mismatch: {name}"
                    )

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

    detailed_path = (
        TABLES_DIR / "fair_comparison_detailed.csv"
    )

    df.to_csv(detailed_path, index=False)

    summary = (
        df.groupby(
            ["length", "algorithm"]
        )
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

    summary_path = (
        TABLES_DIR / "fair_comparison_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    create_plots(summary)

    print("\n=== FAIR COMPARISON RESULTS ===")
    print(summary.round(3).to_string(index=False))

    print("\nResults saved successfully.")

    return df, summary


def create_plots(summary):

    metrics = [
        (
            "mean_energy",
            "Average Energy",
            "fair_energy.png"
        ),
        (
            "mean_time",
            "Average Execution Time (s)",
            "fair_time.png"
        ),
        (
            "mean_memory",
            "Average Peak Memory (KiB)",
            "fair_memory.png"
        ),
        (
            "mean_evaluations",
            "Average Energy Evaluations",
            "fair_evaluations.png"
        )
    ]

    for column, ylabel, filename in metrics:

        fig, ax = plt.subplots(figsize=(9, 5))

        for name, group in summary.groupby(
            "algorithm"
        ):

            group = group.sort_values("length")

            ax.plot(
                group["length"],
                group[column],
                marker="o",
                label=name
            )

        ax.set_xlabel("Protein Length")
        ax.set_ylabel(ylabel)
        ax.set_title(
            ylabel + " vs Protein Length"
        )

        ax.legend()
        ax.grid(alpha=0.3)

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
        default=20
    )

    args = parser.parse_args()

    run_experiments(repeats=args.repeats)
