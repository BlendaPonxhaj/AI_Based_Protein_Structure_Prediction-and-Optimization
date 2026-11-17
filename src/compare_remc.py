
import csv
import subprocess
import time
import argparse

from pathlib import Path
from statistics import mean

from src.benchmark_literature import CASES, solve
from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


BINARY = Path(
    "src/native/hp_remc.exe"
).resolve()


def solve_remc(sequence, seed, seconds, share):

    started = time.perf_counter()

    process = subprocess.run(
        [
            str(BINARY),
            sequence,
            str(seed),
            "300",
            str(seconds * 0.95),
            "1000",
            str(share)
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=seconds + 3
    )

    wall = time.perf_counter() - started

    lines = process.stdout.strip().splitlines()

    fields = lines[0].split()

    contacts = -int(fields[1])
    upper = int(fields[2])

    coords = tuple(
        tuple(map(int, p.split(",")))
        for p in lines[1].split()[1:]
    )

    protein = Protein(
        sequence,
        coords
    )

    assert len(coords) == len(sequence)
    assert is_valid(protein)
    assert energy(protein) == -contacts

    assert upper == contact_upper_bound(sequence)
    assert contacts <= upper

    remc = lines[2].split()

    assert remc[0] == "REMC"

    return {
        "contacts": contacts,
        "energy": -contacts,
        "upper_bound": upper,
        "certified_upper": upper,
        "status": (
            "OPTIMAL"
            if contacts == upper
            else "FEASIBLE"
        ),
        "wall_seconds": wall,
        "overrun": int(wall > seconds),
        "attempts": int(remc[1]),
        "valid_moves": int(remc[2]),
        "accepted_moves": int(remc[3]),
        "exchanges": int(remc[4])
    }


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
        "--share",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--tag",
        default="literature"
    )

    args = parser.parse_args()

    if (
        args.seconds <= 0
        or args.repeats < 1
        or not 0 < args.share < 1
    ):
        parser.error("Invalid parameters")

    output = (
        Path("results/optimized")
        / f"remc_{args.tag}"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    gains = []

    print(
        "CASE      N   REF   HYBRID   "
        "REMC   GAIN"
    )

    for i, (name, n, ref, sequence) in enumerate(CASES):

        # Retain the validated exact/heuristic
        # Hybrid for short proteins.

        if n <= 30:
            continue

        assert len(sequence) == n

        scores = {
            "Hybrid": [],
            "REMC": []
        }

        for rep in range(args.repeats):

            seed = 5001 + i * 100 + rep

            order = ["Hybrid", "REMC"]

            if (i + rep) % 2:
                order.reverse()

            for method in order:

                if method == "Hybrid":

                    result = solve(
                        sequence,
                        seed,
                        args.seconds,
                        "Hybrid"
                    )

                    result.update({
                        "attempts": "",
                        "valid_moves": "",
                        "accepted_moves": "",
                        "exchanges": ""
                    })

                else:

                    result = solve_remc(
                        sequence,
                        seed,
                        args.seconds,
                        args.share
                    )

                scores[method].append(
                    result["contacts"]
                )

                rows.append({
                    "case": name,
                    "sequence": sequence,
                    "length": n,
                    "seed": seed,
                    "algorithm": method,
                    "reference_contacts": ref,
                    **result,
                    "reference_ratio": (
                        100 * result["contacts"] / ref
                    ),
                    "upper_ratio": (
                        100 * result["contacts"]
                        / result["upper_bound"]
                    )
                })

        hybrid_mean = mean(scores["Hybrid"])
        remc_mean = mean(scores["REMC"])

        gain = remc_mean - hybrid_mean

        gains.append(gain)

        print(
            f"{name:8} {n:3} {ref:5} "
            f"{hybrid_mean:8.2f} "
            f"{remc_mean:7.2f} "
            f"{gain:+6.2f}",
            flush=True
        )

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

    print("\nOVERALL RESULTS")

    for method in ("Hybrid", "REMC"):

        group = [
            r for r in rows
            if r["algorithm"] == method
        ]

        print(
            f"{method:8} "
            f"Reference="
            f"{mean(r['reference_ratio'] for r in group):.2f}% "
            f"Upper="
            f"{mean(r['upper_ratio'] for r in group):.2f}% "
            f"Wall="
            f"{mean(r['wall_seconds'] for r in group):.4f}s "
            f"Overruns="
            f"{sum(r['overrun'] for r in group)}/{len(group)}"
        )

    print(
        "\nREMC vs Hybrid:",
        sum(g > 0 for g in gains), "wins /",
        sum(g == 0 for g in gains), "ties /",
        sum(g < 0 for g in gains), "losses"
    )

    print(
        "Saved:",
        output / "detailed.csv"
    )


if __name__ == "__main__":
    main()
