from pathlib import Path

import matplotlib.pyplot as plt

from src.protein import Protein


def plot_protein(protein: Protein, path: str):
    fig, ax = plt.subplots(figsize=(6, 6))

    xs, ys = zip(*protein.coords)

    ax.plot(
        xs,
        ys,
        "-",
        color="gray",
        zorder=1
    )

    for (x, y), aa in zip(
        protein.coords,
        protein.sequence
    ):
        color = (
            "royalblue"
            if aa == "H"
            else "orange"
        )

        ax.scatter(
            [x],
            [y],
            color=color,
            s=160,
            zorder=2
        )

        ax.text(
            x,
            y,
            aa,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            zorder=3
        )

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_title("2D HP protein fold")

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        path,
        dpi=170,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_history(
    series: dict[str, list[int]],
    path: str
):
    fig, ax = plt.subplots()

    for label, history in series.items():
        ax.plot(history, label=label)

    ax.set(
        xlabel="Iteration",
        ylabel="Best energy",
        title="Optimization progress"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        path,
        dpi=170,
        bbox_inches="tight"
    )

    plt.close(fig)