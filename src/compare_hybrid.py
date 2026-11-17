
import csv
import random
import subprocess
import time

from pathlib import Path
from statistics import mean

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


ROOT = Path("src/native").resolve()

BINARIES = {
    "Sparse": ROOT / "beam_hp_sparse.exe",
    "Hybrid": ROOT / "hp_hybrid.exe"
}

LENGTHS = (20, 25, 28, 30, 32, 40)

SECONDS = 2.0
NATIVE_SECONDS = 1.9
REPEATS = 2
WIDTH = 300

rng = random.Random(836291)

rows = []
gains = []


def solve(method, sequence, seed):

    started = time.perf_counter()

    process = subprocess.run(
        [
            str(BINARIES[method]),
            sequence,
            str(seed),
            str(WIDTH),
            str(NATIVE_SECONDS),
            "1000"
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5
    )

    wall = time.perf_counter() - started

    lines = process.stdout.strip().splitlines()

    result = lines[0].split()

    contacts = -int(result[1])
    upper = int(result[2])

    coords = tuple(
        tuple(map(int, p.split(",")))
        for p in lines[1].split()[1:]
    )

    protein = Protein(sequence, coords)

    assert len(coords) == len(sequence)
    assert is_valid(protein)
    assert energy(protein) == -contacts

    assert upper == contact_upper_bound(sequence)
    assert contacts <= upper

    certified_upper = upper

    status = (
        "OPTIMAL"
        if contacts == upper
        else "FEASIBLE"
    )

    exact_nodes = 0

    if method == "Hybrid":

        cert = lines[2].split()

        assert cert[0] == "CERTIFICATE"

        status = cert[1]
        certified_upper = int(cert[2])
        exact_nodes = int(cert[3])

        assert status in ("OPTIMAL", "FEASIBLE")
        assert contacts <= certified_upper <= upper

        if status == "OPTIMAL":
            assert contacts == certified_upper

    return {
        "contacts": contacts,
        "upper_bound": upper,
        "certified_upper": certified_upper,
        "status": status,
        "ratio": (
            100 * contacts / upper
            if upper else 100.0
        ),
        "gap": upper - contacts,
        "wall": wall,
        "overrun": int(wall > SECONDS),
        "exact_nodes": exact_nodes
    }


output = Path("results/optimized/hybrid_validation")
output.mkdir(parents=True, exist_ok=True)

print(
    "CASE     UB   SPARSE   HYBRID   GAIN   CERTIFIED"
)

for n in LENGTHS:

    for j, density in enumerate(
        (0.3, 0.5, 0.7), 1
    ):

        sequence = "".join(
            "H" if rng.random() < density else "P"
            for _ in range(n)
        )

        case = f"n{n}_{j}"

        scores = {
            "Sparse": [],
            "Hybrid": []
        }

        certified = 0

        for rep in range(REPEATS):

            seed = 123 + n * 1000 + j * 100 + rep

            order = ["Sparse", "Hybrid"]

            if (n + j + rep) % 2:
                order.reverse()

            pair = {}

            for method in order:

                result = solve(
                    method,
                    sequence,
                    seed
                )

                pair[method] = result

                scores[method].append(
                    result["contacts"]
                )

                rows.append({
                    "case": case,
                    "sequence": sequence,
                    "length": n,
                    "seed": seed,
                    "algorithm": method,
                    **result
                })

            assert (
                pair["Sparse"]["contacts"]
                <= pair["Hybrid"]["certified_upper"]
            ), "Certified upper bound violated"

            certified += (
                pair["Hybrid"]["status"] == "OPTIMAL"
            )

        sparse_mean = mean(scores["Sparse"])
        hybrid_mean = mean(scores["Hybrid"])

        gain = hybrid_mean - sparse_mean
        gains.append(gain)

        upper = contact_upper_bound(sequence)

        print(
            f"{case:8} {upper:3} "
            f"{sparse_mean:8.2f} "
            f"{hybrid_mean:8.2f} "
            f"{gain:+6.2f} "
            f"{certified}/{REPEATS}",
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

for method in BINARIES:

    group = [
        r for r in rows
        if r["algorithm"] == method
    ]

    optimal = sum(
        r["status"] == "OPTIMAL"
        for r in group
    )

    print(
        f"{method:8} "
        f"Upper={mean(r['ratio'] for r in group):.2f}% "
        f"Gap={mean(r['gap'] for r in group):.2f} "
        f"Wall={mean(r['wall'] for r in group):.4f}s "
        f"Optimal={optimal}/{len(group)} "
        f"Overruns={sum(r['overrun'] for r in group)}"
    )


wins = sum(g > 0 for g in gains)
ties = sum(g == 0 for g in gains)
losses = sum(g < 0 for g in gains)

print(
    f"\nHybrid vs Sparse: "
    f"{wins} wins / {ties} ties / {losses} losses"
)


print("\nRESULTS BY LENGTH")

for n in LENGTHS:

    print(f"\nN={n}")

    for method in BINARIES:

        group = [
            r for r in rows
            if r["length"] == n
            and r["algorithm"] == method
        ]

        print(
            f"{method:8} "
            f"Upper={mean(r['ratio'] for r in group):.2f}% "
            f"Wall={mean(r['wall'] for r in group):.4f}s "
            f"Optimal="
            f"{sum(r['status'] == 'OPTIMAL' for r in group)}"
            f"/{len(group)}"
        )

print("\nSaved:", output / "detailed.csv")
