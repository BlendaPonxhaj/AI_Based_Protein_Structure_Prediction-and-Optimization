import csv
import random

from pathlib import Path
from statistics import mean

import src.benchmark_final as benchmark

from src.benchmark_literature import CASES


ROOT = Path("src/native").resolve()

BINARIES = {
    "Certified": ROOT / "hp_certified.exe",
    "Anchored": ROOT / "hp_anchor.exe"
}

SECONDS = 2.0
REPEATS = 3

rng = random.Random(718923)

cases = []
rows = []
gains = []


# Literature case.

for name, n, ref, seq in CASES:

    if name == "S1-8":
        cases.append((name, seq))


# Independent terminal-rich sequences.

def terminal():

    residues = list("HHHHHHHHHPPP")

    rng.shuffle(residues)

    return "".join(residues)


for n in (40, 48, 64):

    for j, density in enumerate((0.45, 0.7), 1):

        middle = "".join(
            "H" if rng.random() < density else "P"
            for _ in range(n - 24)
        )

        seq = terminal() + middle + terminal()

        cases.append((f"n{n}_{j}", seq))


def solve(method, seq, seed):

    original = benchmark.BINARY

    try:

        benchmark.BINARY = BINARIES[method]

        return benchmark.solve_final(
            seq,
            seed,
            SECONDS
        )

    finally:

        benchmark.BINARY = original


print(
    "CASE      N    UB   CERTIFIED   ANCHORED   GAIN"
)

for i, (name, seq) in enumerate(cases):

    scores = {
        "Certified": [],
        "Anchored": []
    }

    for rep in range(REPEATS):

        seed = 718923 + i * 100 + rep

        order = ["Certified", "Anchored"]

        if (i + rep) % 2:
            order.reverse()

        for method in order:

            result = solve(
                method,
                seq,
                seed
            )

            contacts = result["contacts"]
            upper = result["upper_bound"]

            scores[method].append(contacts)

            rows.append({
                "case": name,
                "sequence": seq,
                "length": len(seq),
                "seed": seed,
                "algorithm": method,
                **result,
                "ratio": (
                    100 * contacts / upper
                    if upper else 100.0
                )
            })

    old = mean(scores["Certified"])
    new = mean(scores["Anchored"])

    gain = new - old

    gains.append(gain)

    print(
        f"{name:8} "
        f"{len(seq):3} "
        f"{upper:5} "
        f"{old:11.2f} "
        f"{new:10.2f} "
        f"{gain:+7.2f}",
        flush=True
    )


print("\nOVERALL RESULTS")

for method in BINARIES:

    group = [
        r for r in rows
        if r["algorithm"] == method
    ]

    print(
        f"{method:10} "
        f"Upper={mean(r['ratio'] for r in group):.2f}% "
        f"Wall={mean(r['wall_seconds'] for r in group):.4f}s "
        f"Overruns={sum(r['overrun'] for r in group)}"
    )


print(
    "\nAnchored vs Certified:",
    sum(g > 0 for g in gains), "wins /",
    sum(g == 0 for g in gains), "ties /",
    sum(g < 0 for g in gains), "losses"
)

output = Path("results/optimized/anchor_validation")

output.mkdir(parents=True, exist_ok=True)

with (output / "detailed.csv").open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", output / "detailed.csv")