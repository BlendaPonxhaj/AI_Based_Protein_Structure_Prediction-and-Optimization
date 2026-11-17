
import argparse
import csv
import random
import subprocess
import time

from pathlib import Path
from statistics import mean

from src.benchmark_literature import CASES, solve
from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


BINARY = Path(
    "src/native/hp_final.exe"
).resolve()


def solve_final(sequence, seed, seconds):

    start = time.perf_counter()

    process = subprocess.run([
        str(BINARY),
        sequence,
        str(seed),
        "300",
        str(seconds * 0.95),
        "1000"
    ],
        capture_output=True,
        text=True,
        check=True,
        timeout=seconds + 3
    )

    wall = time.perf_counter() - start

    lines = process.stdout.strip().splitlines()

    fields = lines[0].split()

    assert fields[0] == "RESULT"

    contacts = -int(fields[1])
    upper = int(fields[2])

    coords = tuple(
        tuple(map(int, p.split(",")))
        for p in lines[1].split()[1:]
    )

    protein = Protein(sequence, coords)

    assert len(coords) == len(sequence)
    assert is_valid(protein)
    assert energy(protein) == -contacts
    assert upper == contact_upper_bound(sequence)
    assert 0 <= contacts <= upper

    cert = next(
        line.split()
        for line in lines
        if line.startswith("CERTIFICATE ")
    )

    status = cert[1]
    certified_upper = int(cert[2])

    assert status in ("OPTIMAL", "FEASIBLE")
    assert contacts <= certified_upper <= upper

    if status == "OPTIMAL":
        assert contacts == certified_upper

    return {
        "contacts": contacts,
        "energy": -contacts,
        "upper_bound": upper,
        "certified_upper": certified_upper,
        "status": status,
        "wall_seconds": wall,
        "overrun": int(wall > seconds)
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds", type=float, default=2.0
    )

    parser.add_argument(
        "--repeats", type=int, default=3
    )

    args = parser.parse_args()

    if args.seconds <= 0 or args.repeats < 1:
        parser.error("Invalid arguments")

    rng = random.Random(284719)

    cases = []

    # Literature benchmark.
    for name, n, ref, seq in CASES:

        assert len(seq) == n

        cases.append((
            "Literature", name, seq, ref
        ))

    # New independent holdout.
    for n in (20, 30, 48, 64, 85, 120):

        for j, density in enumerate(
            (0.3, 0.5, 0.7), 1
        ):

            seq = "".join(
                "H" if rng.random() < density else "P"
                for _ in range(n)
            )

            cases.append((
                "Holdout", f"n{n}_{j}", seq, None
            ))

    output = Path(
        "results/optimized/final_validation"
    )

    output.mkdir(parents=True, exist_ok=True)

    rows = []
    comparisons = []

    print(
        "DATASET      CASE      N   UB "
        " HYBRID   AHPFO    GAIN"
    )

    for i, (dataset, name, seq, ref) in enumerate(cases):

        scores = {
            "Hybrid": [],
            "AHPFO": []
        }

        for rep in range(args.repeats):

            seed = 284719 + i * 100 + rep

            order = ["Hybrid", "AHPFO"]

            if (i + rep) % 2:
                order.reverse()

            pair = {}

            for method in order:

                if method == "Hybrid":

                    result = solve(
                        seq,
                        seed,
                        args.seconds,
                        "Hybrid"
                    )

                else:

                    result = solve_final(
                        seq,
                        seed,
                        args.seconds
                    )

                contacts = result["contacts"]
                upper = result["upper_bound"]

                pair[method] = result

                scores[method].append(contacts)

                if ref is not None:
                    assert result["certified_upper"] >= ref

                rows.append({
                    "dataset": dataset,
                    "case": name,
                    "sequence": seq,
                    "length": len(seq),
                    "seed": seed,
                    "algorithm": method,
                    **result,
                    "gap": upper - contacts,
                    "certified_gap": (
                        result["certified_upper"]
                        - contacts
                    ),
                    "upper_ratio": (
                        100 * contacts / upper
                        if upper else 100.0
                    ),
                    "reference": ref,
                    "reference_ratio": (
                        100 * contacts / ref
                        if ref else None
                    )
                })

            assert (
                pair["Hybrid"]["contacts"]
                <= pair["AHPFO"]["certified_upper"]
            )

            assert (
                pair["AHPFO"]["contacts"]
                <= pair["Hybrid"]["certified_upper"]
            )

        hybrid_mean = mean(scores["Hybrid"])
        final_mean = mean(scores["AHPFO"])

        gain = final_mean - hybrid_mean

        comparisons.append({
            "dataset": dataset,
            "case": name,
            "gain": gain
        })

        print(
            f"{dataset:12} "
            f"{name:8} "
            f"{len(seq):3} "
            f"{contact_upper_bound(seq):4} "
            f"{hybrid_mean:8.2f} "
            f"{final_mean:8.2f} "
            f"{gain:+7.2f}",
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

    for dataset in ("Literature", "Holdout"):

        print(f"\n{dataset.upper()} RESULTS")

        for method in ("Hybrid", "AHPFO"):

            group = [
                r for r in rows
                if r["dataset"] == dataset
                and r["algorithm"] == method
            ]

            print("\nAlgorithm:", method)
            print("Runs:", len(group))

            print(
                "Upper ratio:",
                f"{mean(r['upper_ratio'] for r in group):.2f}%"
            )

            print(
                "Mean gap:",
                f"{mean(r['gap'] for r in group):.2f}"
            )

            print(
                "Mean certified gap:",
                f"{mean(r['certified_gap'] for r in group):.2f}"
            )

            print(
                "Mean wall time:",
                f"{mean(r['wall_seconds'] for r in group):.4f}s"
            )

            print(
                "Proven optimal:",
                sum(
                    r["status"] == "OPTIMAL"
                    for r in group
                ),
                "/", len(group)
            )

            print(
                "Overruns:",
                sum(r["overrun"] for r in group),
                "/", len(group)
            )

            if dataset == "Literature":

                print(
                    "Reference ratio:",
                    f"{mean(r['reference_ratio'] for r in group):.2f}%"
                )

                print(
                    "Reference hits:",
                    sum(
                        r["contacts"] >= r["reference"]
                        for r in group
                    ),
                    "/", len(group)
                )

        gains = [
            r["gain"]
            for r in comparisons
            if r["dataset"] == dataset
        ]

        print(
            "\nAHPFO vs Hybrid:",
            sum(g > 0 for g in gains), "wins /",
            sum(g == 0 for g in gains), "ties /",
            sum(g < 0 for g in gains), "losses"
        )

    print(
        "\nSaved:",
        output / "detailed.csv"
    )


if __name__ == "__main__":
    main()
