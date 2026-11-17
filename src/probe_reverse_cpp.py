
"""Compare forward C++ Sparse with reverse-direction search.

Diagnostic: each direction gets its own time budget.
These are NOT two searches within one shared 2-second budget.
"""

import argparse
import csv
import subprocess
import sys
import time

from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


EXE = Path(
    "src/native/beam_hp_sparse.exe"
    if sys.platform == "win32"
    else "src/native/beam_hp_sparse"
)

SOURCE = Path(
    "results/optimized/cpp_sparse_n80_holdout/detailed.csv"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seconds", type=float, default=2.0
    )

    args = parser.parse_args()

    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    if not EXE.is_file() or not SOURCE.is_file():
        parser.error("Missing C++ binary or holdout CSV")

    with SOURCE.open(
        newline="", encoding="utf-8"
    ) as f:
        originals = [
            r for r in csv.DictReader(f)
            if r["algorithm"] == "Sparse"
        ]

    if not originals:
        parser.error("No Sparse records found")

    output = Path(
        "results/optimized/reverse_probe/detailed.csv"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    rows = []

    for index, old in enumerate(originals, 1):
        sequence = old["sequence"]
        reversed_sequence = sequence[::-1]
        seed = int(old["seed"])
        upper = int(old["upper_bound"])

        if (
            contact_upper_bound(sequence) != upper
            or contact_upper_bound(reversed_sequence) != upper
        ):
            raise AssertionError("Upper-bound mismatch")

        command = [
            str(EXE.resolve()),
            reversed_sequence,
            str(seed),
            "300",
            str(args.seconds),
            "1000"
        ]

        started = time.perf_counter()

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=args.seconds + 5
        )

        wall = time.perf_counter() - started
        lines = process.stdout.strip().splitlines()

        if (
            len(lines) != 2
            or not lines[0].startswith("RESULT ")
            or not lines[1].startswith("COORDS ")
        ):
            raise RuntimeError("Invalid C++ output")

        fields = lines[0].split()[1:]

        if len(fields) != 14:
            raise RuntimeError("Incorrect C++ statistics")

        result_energy = int(fields[0])

        coordinates = tuple(
            tuple(map(int, point.split(",")))
            for point in lines[1].split()[1:]
        )

        # Restore coordinates to the original sequence order.
        protein = Protein(
            sequence,
            coordinates[::-1]
        )

        if (
            not is_valid(protein)
            or energy(protein) != result_energy
        ):
            raise AssertionError(
                "Invalid reversed structure or energy"
            )

        if -result_energy > upper:
            raise AssertionError("Upper bound violated")

        forward = int(old["contacts"])
        reverse = -result_energy

        rows.append({
            "case": old["case"],
            "sequence": sequence,
            "seed": seed,
            "upper_bound": upper,
            "forward_contacts": forward,
            "reverse_contacts": reverse,
            "gain": reverse - forward,
            "reverse_wall_s": round(wall, 5),
            "reverse_generated": int(fields[7])
        })

        print(
            f'[{index}/{len(originals)}] '
            f'{old["case"]}: '
            f'forward={forward} '
            f'reverse={reverse} '
            f'gain={reverse-forward:+}',
            flush=True
        )

        with output.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    groups = defaultdict(list)

    for row in rows:
        groups[row["case"]].append(row)

    wins = ties = losses = 0

    print("\nPER-CASE MEANS")

    for case, group in sorted(groups.items()):
        forward = mean(
            r["forward_contacts"] for r in group
        )

        reverse = mean(
            r["reverse_contacts"] for r in group
        )

        gain = reverse - forward

        wins += gain > 0
        ties += gain == 0
        losses += gain < 0

        print(
            f"{case}: "
            f"forward={forward:.2f}, "
            f"reverse={reverse:.2f}, "
            f"gain={gain:+.2f}"
        )

    print(
        f"\nReverse vs Forward: "
        f"{wins} wins / {ties} ties / {losses} losses"
    )

    forward_pct = mean(
        100 * r["forward_contacts"] / r["upper_bound"]
        for r in rows
    )

    reverse_pct = mean(
        100 * r["reverse_contacts"] / r["upper_bound"]
        for r in rows
    )

    print(
        f"Upper bound: "
        f"Forward={forward_pct:.2f}% "
        f"Reverse={reverse_pct:.2f}%"
    )

    print("Saved:", output)
    print(
        "NOTE: The two directions were tested "
        "with separate budgets."
    )


if __name__ == "__main__":
    main()
