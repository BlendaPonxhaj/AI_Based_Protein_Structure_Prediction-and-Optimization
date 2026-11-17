import csv
import random

from pathlib import Path
from statistics import mean

from src.benchmark_literature import CASES, solve
from src.compare_remc import solve_remc

SECONDS = 2.0
REPEATS = 3

rng = random.Random(917362)

output = Path("results/optimized/adaptive_remc")
output.mkdir(parents=True, exist_ok=True)

rows = []
comparisons = []
cases = []

# Independent random sequences.
for n in (48, 64, 85, 120):

    for j, density in enumerate((0.3, 0.5, 0.7), 1):

        sequence = "".join(
            "H" if rng.random() < density else "P"
            for _ in range(n)
        )

        cases.append((
            "Holdout",
            f"n{n}_{j}",
            sequence,
            None
        ))

# Literature sequences.
for name, n, reference, sequence in CASES:

    if n > 30:

        cases.append((
            "Literature",
            name,
            sequence,
            reference
        ))


def run(method, sequence, seed):

    if method == "Hybrid":

        return solve(
            sequence,
            seed,
            SECONDS,
            "Hybrid"
        )

    share = 0.2 if len(sequence) <= 64 else 0.8

    return solve_remc(
        sequence,
        seed,
        SECONDS,
        share
    )


print(
    "DATASET      CASE      UB   HYBRID   "
    "ADAPTIVE   GAIN"
)

for i, (dataset, name, sequence, reference) in enumerate(cases):

    scores = {
        "Hybrid": [],
        "Adaptive": []
    }

    n = len(sequence)

    for rep in range(REPEATS):

        seed = 917362 + i * 100 + rep

        order = ["Hybrid", "Adaptive"]

        if (i + rep) % 2:
            order.reverse()

        for method in order:

            result = run(method, sequence, seed)

            contacts = result["contacts"]
            upper = result["upper_bound"]

            scores[method].append(contacts)

            rows.append({
                "dataset": dataset,
                "case": name,
                "sequence": sequence,
                "length": n,
                "seed": seed,
                "algorithm": method,
                "beam_share": (
                    1.0 if method == "Hybrid"
                    else (0.2 if n <= 64 else 0.8)
                ),
                "contacts": contacts,
                "energy": -contacts,
                "upper_bound": upper,
                "gap": upper - contacts,
                "upper_ratio": (
                    100 * contacts / upper
                    if upper else 100.0
                ),
                "reference": reference,
                "reference_ratio": (
                    100 * contacts / reference
                    if reference else None
                ),
                "wall": result["wall_seconds"],
                "overrun": result["overrun"]
            })

    hybrid = mean(scores["Hybrid"])
    adaptive = mean(scores["Adaptive"])

    gain = adaptive - hybrid

    comparisons.append({
        "dataset": dataset,
        "case": name,
        "length": n,
        "gain": gain
    })

    print(
        f"{dataset:12} "
        f"{name:8} "
        f"{upper:3} "
        f"{hybrid:8.2f} "
        f"{adaptive:10.2f} "
        f"{gain:+6.2f}",
        flush=True
    )

    with (output / "detailed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


for dataset in ("Holdout", "Literature"):

    print(f"\n{dataset.upper()} RESULTS")

    for method in ("Hybrid", "Adaptive"):

        group = [
            r for r in rows
            if r["dataset"] == dataset
            and r["algorithm"] == method
        ]

        print(
            f"{method:10} "
            f"Upper={mean(r['upper_ratio'] for r in group):.2f}% "
            f"Gap={mean(r['gap'] for r in group):.2f} "
            f"Wall={mean(r['wall'] for r in group):.4f}s "
            f"Overruns={sum(r['overrun'] for r in group)}"
            f"/{len(group)}"
        )

        if dataset == "Literature":

            print(
                "Reference ratio:",
                f"{mean(r['reference_ratio'] for r in group):.2f}%"
            )

    gains = [
        r["gain"] for r in comparisons
        if r["dataset"] == dataset
    ]

    print(
        "Adaptive vs Hybrid:",
        sum(g > 0 for g in gains), "wins /",
        sum(g == 0 for g in gains), "ties /",
        sum(g < 0 for g in gains), "losses"
    )


print("\nHOLDOUT BY LENGTH")

for n in (48, 64, 85, 120):

    print(f"\nN={n}")

    for method in ("Hybrid", "Adaptive"):

        group = [
            r for r in rows
            if r["dataset"] == "Holdout"
            and r["length"] == n
            and r["algorithm"] == method
        ]

        print(
            f"{method:10} "
            f"Upper={mean(r['upper_ratio'] for r in group):.2f}% "
            f"Gap={mean(r['gap'] for r in group):.2f}"
        )

print("\nSaved:", output / "detailed.csv")