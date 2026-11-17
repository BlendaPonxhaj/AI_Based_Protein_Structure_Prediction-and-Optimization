
"""Fair holdout: Sparse C++ vs H-Core Hybrid C++."""

import argparse
import csv
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "src" / "native"
EXT = ".exe" if sys.platform == "win32" else ""

BINARIES = {
    "Sparse": NATIVE / ("beam_hp_sparse" + EXT),
    "HCore": NATIVE / ("beam_hp_hcore" + EXT),
}


def solve(label, seq, seed, seconds, width):
    # Reserve 5% for process startup and overhead.
    native_budget = seconds * 0.95

    command = [
        str(BINARIES[label].resolve()),
        seq,
        str(seed),
        str(width),
        str(native_budget),
        "1000",
    ]

    started = time.perf_counter()

    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
        timeout=seconds + 2.0,
    )

    wall = time.perf_counter() - started
    lines = proc.stdout.strip().splitlines()

    if (
        len(lines) != 2
        or not lines[0].startswith("RESULT ")
        or not lines[1].startswith("COORDS ")
    ):
        raise RuntimeError(
            f"Unexpected output from {label}: "
            f"{proc.stdout[:400]!r}"
        )

    parts = lines[0].split()[1:]

    if len(parts) != 14:
        raise RuntimeError(
            f"Expected 14 result fields from {label}"
        )

    score = int(parts[0])
    upper = int(parts[1])

    points = tuple(
        tuple(map(int, p.split(",")))
        for p in lines[1].split()[1:]
    )

    protein = Protein(seq, points)

    if not is_valid(protein) or energy(protein) != score:
        raise AssertionError(
            f"Invalid structure from {label}"
        )

    if (
        upper != contact_upper_bound(seq)
        or -score > upper
    ):
        raise AssertionError(
            f"Incorrect upper bound in {label}"
        )

    return {
        "contacts": -score,
        "upper_bound": upper,
        "ratio_pct": (
            100.0 * (-score) / upper
            if upper else 100.0
        ),
        "wall_seconds": wall,
        "overrun": int(wall > seconds),
        "native_seconds": float(parts[2]),
        "generated": int(parts[7]),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds", type=float, default=2.0
    )
    parser.add_argument(
        "--repeats", type=int, default=3
    )
    parser.add_argument(
        "--per-length", type=int, default=3
    )
    parser.add_argument(
        "--lengths", default="70,80,100"
    )
    parser.add_argument(
        "--seed", type=int, default=20261117
    )
    parser.add_argument(
        "--width", type=int, default=300
    )
    parser.add_argument(
        "--tag", default="holdout"
    )

    args = parser.parse_args()

    lengths = [
        int(x.strip())
        for x in args.lengths.split(",")
    ]

    if (
        args.seconds <= 0
        or args.repeats < 1
        or args.per_length < 1
        or args.width < 1
        or not lengths
        or any(n < 3 or n > 200 for n in lengths)
    ):
        parser.error("Invalid benchmark parameters")

    for label, binary in BINARIES.items():
        if not binary.is_file():
            parser.error(
                f"Missing compiled {label}: {binary}"
            )

    rng = random.Random(args.seed)
    cases = []

    for n in lengths:
        for j in range(args.per_length):
            density = (0.30, 0.50, 0.70)[j % 3]

            sequence = "".join(
                "H" if rng.random() < density else "P"
                for _ in range(n)
            )

            cases.append(
                (f"n{n}_{j+1}", sequence)
            )

    directory = (
        ROOT / "results" / "optimized"
        / f"cpp_hcore_{args.tag}"
    )
    directory.mkdir(
        parents=True, exist_ok=True
    )

    filepath = directory / "detailed.csv"

    rows = []
    case_gains = []

    for index, (case, sequence) in enumerate(cases):
        by_method = {
            "Sparse": [],
            "HCore": [],
        }

        for repeat in range(args.repeats):
            run_seed = (
                args.seed + 1000
                + index * 101 + repeat
            )

            order = ["Sparse", "HCore"]

            if (index + repeat) % 2:
                order.reverse()

            for label in order:
                result = solve(
                    label,
                    sequence,
                    run_seed,
                    args.seconds,
                    args.width,
                )

                rows.append({
                    "case": case,
                    "sequence": sequence,
                    "length": len(sequence),
                    "seed": run_seed,
                    "algorithm": label,
                    **result,
                })

                by_method[label].append(
                    result["contacts"]
                )

        sparse = mean(by_method["Sparse"])
        hcore = mean(by_method["HCore"])
        gain = hcore - sparse

        case_gains.append(gain)
        upper = contact_upper_bound(sequence)

        print(
            f"{case:8} UB={upper:3} "
            f"Sparse={sparse:6.2f} "
            f"HCore={hcore:6.2f} "
            f"gain={gain:+.2f}",
            flush=True,
        )

        with filepath.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    wins = sum(g > 0 for g in case_gains)
    ties = sum(g == 0 for g in case_gains)
    losses = sum(g < 0 for g in case_gains)

    print(
        f"\nHCore vs Sparse: "
        f"{wins} wins / "
        f"{ties} ties / "
        f"{losses} losses"
    )

    for label in BINARIES:
        group = [
            r for r in rows
            if r["algorithm"] == label
        ]

        print(
            f"{label:6} "
            f"upper_bound="
            f"{mean(r['ratio_pct'] for r in group):.2f}% "
            f"wall="
            f"{mean(r['wall_seconds'] for r in group):.3f}s "
            f"overruns="
            f"{sum(r['overrun'] for r in group)}/{len(group)} "
            f"generated="
            f"{mean(r['generated'] for r in group):.0f}"
        )

    print(
        "Saved:",
        filepath.relative_to(ROOT)
    )


if __name__ == "__main__":
    main()
