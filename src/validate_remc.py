import csv
import random

from pathlib import Path
from statistics import mean

from src.benchmark_literature import solve
from src.compare_remc import solve_remc

LENGTHS = (40, 60, 64, 80, 100, 120)
DENSITIES = (0.3, 0.5, 0.7)

SECONDS = 2.0
REPEATS = 3
SHARE = 0.2

rng = random.Random(734921)

rows = []
gains = []

output = Path("results/optimized/remc_holdout")
output.mkdir(parents=True, exist_ok=True)

print("CASE      UB   HYBRID   REMC   GAIN")

for n in LENGTHS:

    for j, density in enumerate(DENSITIES, 1):

        sequence = "".join(
            "H" if rng.random() < density else "P"
            for _ in range(n)
        )

        name = f"n{n}_{j}"

        scores = {
            "Hybrid": [],
            "REMC": []
        }

        for rep in range(REPEATS):

            seed = 734921 + n * 1000 + j * 100 + rep

            order = ["Hybrid", "REMC"]

            if (n + j + rep) % 2:
                order.reverse()

            for method in order:

                if method == "Hybrid":
                    result = solve(
                        sequence,
                        seed,
                        SECONDS,
                        "Hybrid"
                    )
                else:
                    result = solve_remc(
                        sequence,
                        seed,
                        SECONDS,
                        SHARE
                    )

                contacts = result["contacts"]
                upper = result["upper_bound"]

                scores[method].append(contacts)

                rows.append({
                    "case": name,
                    "sequence": sequence,
                    "length": n,
                    "seed": seed,
                    "algorithm": method,
                    "contacts": contacts,
                    "upper_bound": upper,
                    "gap": upper - contacts,
                    "ratio": (
                        100 * contacts / upper
                        if upper else 100.0
                    ),
                    "wall": result["wall_seconds"],
                    "overrun": result["overrun"]
                })

        hybrid = mean(scores["Hybrid"])
        remc = mean(scores["REMC"])

        gain = remc - hybrid

        gains.append(gain)

        print(
            f"{name:8} {upper:3} "
            f"{hybrid:8.2f} "
            f"{remc:6.2f} "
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


print("\nOVERALL RESULTS")

for method in ("Hybrid", "REMC"):

    group = [
        r for r in rows
        if r["algorithm"] == method
    ]

    print(
        f"{method:8} "
        f"Upper={mean(r['ratio'] for r in group):.2f}% "
        f"Gap={mean(r['gap'] for r in group):.2f} "
        f"Wall={mean(r['wall'] for r in group):.4f}s "
        f"Overruns={sum(r['overrun'] for r in group)}"
        f"/{len(group)}"
    )


print(
    "\nREMC vs Hybrid:",
    sum(g > 0 for g in gains), "wins /",
    sum(g == 0 for g in gains), "ties /",
    sum(g < 0 for g in gains), "losses"
)

print("\nRESULTS BY LENGTH")

for n in LENGTHS:

    print(f"\nN={n}")

    for method in ("Hybrid", "REMC"):

        group = [
            r for r in rows
            if r["length"] == n
            and r["algorithm"] == method
        ]

        print(
            f"{method:8} "
            f"Upper={mean(r['ratio'] for r in group):.2f}% "
            f"Gap={mean(r['gap'] for r in group):.2f}"
        )

print("\nSaved:", output / "detailed.csv")