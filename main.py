import argparse

from src.energy import energy
from src.algorithms.genetic_algorithm import run as ga
from src.algorithms.simulated_annealing import run as sa
from src.visualization import plot_protein, plot_history


def main():
    parser = argparse.ArgumentParser(
        description="2D HP protein optimization"
    )

    parser.add_argument(
        "--sequence",
        default="HPHHPHPHHP"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    seq = args.sequence.upper()

    a, ah, ae = ga(
        seq,
        seed=args.seed
    )

    b, bh, be = sa(
        seq,
        seed=args.seed
    )

    print(
        f"GA best energy: {energy(a)}; "
        f"evaluations: {ae}"
    )

    print(
        f"SA best energy: {energy(b)}; "
        f"evaluations: {be}"
    )

    winner = (
        a if energy(a) <= energy(b)
        else b
    )

    plot_protein(
        winner,
        "results/figures/best_structure.png"
    )

    plot_history(
        {
            "GA": ah,
            "SA": bh
        },
        "results/figures/convergence.png"
    )

    print(
        "Saved plots to results/figures/"
    )


if __name__ == "__main__":
    main()