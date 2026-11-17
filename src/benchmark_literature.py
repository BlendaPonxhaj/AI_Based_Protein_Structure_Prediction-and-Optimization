import argparse
import csv
import subprocess
import time

from pathlib import Path
from statistics import mean

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


CASES = [
    ("S1-1", 20, 9,
     "HPHPPHHPHPPHPHHPPHPH"),

    ("S1-2", 24, 9,
     "HHPPHPPHPPHPPHPPHPPHPPHH"),

    ("S1-3", 25, 8,
     "PPHPPHHPPPPHHPPPPHHPPPPHH"),

    ("S1-4", 36, 14,
     "PPPHHPPHHPPPPPHHHHHHHPPHHPPPPHHPPHPP"),

    ("S1-5", 48, 23,
     "PPHPPHHPPHHPPPPPHHHHHHHHHHPPPPPPHHPPHHPPHPPHHHHH"),

    ("S1-6", 50, 21,
     "HHPHPHPHPHHHHPHPPPHPPPHPPPPHPPPHPPPHPHHHHPHPHPHPHH"),

    ("S1-7", 60, 36,
     "PPHHHPHHHHHHHHPPPHHHHHHHHHHPHPPPHHHHHHHHHHHHPPPPHHHHHHPHHPHP"),

    ("S1-8", 64, 42,
     "HHHHHHHHHHHHPHPHPPHHPPHHPPHPPHHPPHHPPHPPHHPPHHPPHPHPHHHHHHHHHHHH"),

    ("S1-9", 85, 53,
     "HHHHPPPPHHHHHHHHHHHHPPPPPP"
     + "HHHHHHHHHHHHPPP" * 3
     + "HPPHHPPHHPPHPH"),

    ("S1-10", 100, 50,
     "PPPHHPPHHHHPPHHHPHHPHHPHHHHPPPPPPPP"
     "HHHHHHPPHHHHHHPPPPPPPPPHPHHPHHHHHHHHHHH"
     "PPHHHPHHPHPPHPHHHPPPPPPHHH"),

    ("S1-11", 100, 48,
     "PPPPPPHPHHPPPPPHHHPHHHHHPHHPPPPHHPPHHP"
     "HHHHHPHHHHHHHHHHPHHPHHHHHHHPPPPPPPPPPP"
     "HHHHHHHPPHPHHHPPPPPPHPHH"),
]


def solve(sequence, seed, seconds, engine):

    binaries = {
        "Hybrid": "hp_hybrid.exe",
        "Sparse": "beam_hp_sparse.exe",
    }

    binary = (
        Path("src/native") / binaries[engine]
    ).resolve()

    started = time.perf_counter()

    process = subprocess.run(
        [
            str(binary),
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

    wall = time.perf_counter() - started

    lines = process.stdout.strip().splitlines()

    fields = lines[0].split()

    contacts = -int(fields[1])
    upper = int(fields[2])

    coords = tuple(
        tuple(map(int, point.split(",")))
        for point in lines[1].split()[1:]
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

    if engine == "Hybrid":

        cert = lines[2].split()

        assert cert[0] == "CERTIFICATE"

        status = cert[1]
        certified_upper = int(cert[2])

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
        "--engine",
        choices=["Hybrid", "Sparse"],
        default="Hybrid"
    )

    args = parser.parse_args()

    if args.seconds <= 0 or args.repeats < 1:
        parser.error("Invalid arguments")

    output = Path(
        "results/optimized/literature_"
        + args.engine.lower()
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    # Validate all benchmark sequences before running.
    for name, length, reference, seq in CASES:

        assert len(seq) == length, (
            f"{name}: expected {length}, "
            f"got {len(seq)}"
        )

        assert set(seq) <= {"H", "P"}

    print(
        "CASE     N   UB   REF   BEST   MEAN   "
        "REF_GAP   REF_HITS   OPTIMAL"
    )

    for index, (name, length, reference, seq) in enumerate(CASES):

        group = []

        for rep in range(args.repeats):

            seed = 12345 + index * 100 + rep

            result = solve(
                seq,
                seed,
                args.seconds,
                args.engine
            )

            row = {
                "case": name,
                "sequence": seq,
                "length": length,
                "seed": seed,
                "algorithm": args.engine,
                "reference_contacts": reference,
                **result,
                "reference_gap": (
                    reference - result["contacts"]
                ),
                "reference_ratio": (
                    100 * result["contacts"]
                    / reference
                ),
                "upper_ratio": (
                    100 * result["contacts"]
                    / result["upper_bound"]
                )
            }

            rows.append(row)
            group.append(row)

        best = max(
            r["contacts"] for r in group
        )

        avg = mean(
            r["contacts"] for r in group
        )

        hits = sum(
            r["contacts"] >= reference
            for r in group
        )

        optimal = sum(
            r["status"] == "OPTIMAL"
            for r in group
        )

        print(
            f"{name:7} "
            f"{length:3} "
            f"{contact_upper_bound(seq):4} "
            f"{reference:5} "
            f"{best:6} "
            f"{avg:6.2f} "
            f"{reference-avg:9.2f} "
            f"{hits}/{args.repeats} "
            f"{optimal}/{args.repeats}",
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

    print("Algorithm:", args.engine)
    print("Runs:", len(rows))

    print(
        "Mean reference ratio:",
        f"{mean(r['reference_ratio'] for r in rows):.2f}%"
    )

    print(
        "Mean upper bound ratio:",
        f"{mean(r['upper_ratio'] for r in rows):.2f}%"
    )

    print(
        "Mean reference gap:",
        f"{mean(r['reference_gap'] for r in rows):.2f}"
    )

    print(
        "Mean wall time:",
        f"{mean(r['wall_seconds'] for r in rows):.4f}s"
    )

    print(
        "Reference hits:",
        sum(
            r["contacts"] >= r["reference_contacts"]
            for r in rows
        ),
        "/",
        len(rows)
    )

    print(
        "Proven optimal:",
        sum(
            r["status"] == "OPTIMAL"
            for r in rows
        ),
        "/",
        len(rows)
    )

    print(
        "Overruns:",
        sum(r["overrun"] for r in rows)
    )

    print(
        "Saved:",
        output / "detailed.csv"
    )


if __name__ == "__main__":
    main()