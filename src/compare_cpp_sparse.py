
"""Compare original C++ against Sparse C++."""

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


NATIVE = Path(__file__).resolve().parent / "native"
EXT = ".exe" if sys.platform == "win32" else ""

BINARY = {
    "Original": NATIVE / ("beam_hp" + EXT),
    "Sparse": NATIVE / ("beam_hp_sparse" + EXT)
}


def launch(label, sequence, seed, seconds, width):
    cmd = [
        str(BINARY[label]),
        sequence,
        str(seed),
        str(width),
        str(seconds),
        "1000"
    ]

    started = time.perf_counter()

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=seconds + 10,
        check=True
    )

    wall = time.perf_counter() - started

    lines = proc.stdout.splitlines()

    if (
        len(lines) != 2
        or not lines[0].startswith("RESULT ")
        or not lines[1].startswith("COORDS")
    ):
        raise RuntimeError(
            f"Malformed C++ output: {label}"
        )

    values = lines[0].split()

    score = int(values[1])
    bound = int(values[2])

    coords = tuple(
        tuple(map(int, p.split(",")))
        for p in lines[1].split()[1:]
    )

    protein = Protein(sequence, coords)

    if (
        not is_valid(protein)
        or energy(protein) != score
    ):
        raise AssertionError(
            f"Invalid fold: {label}"
        )

    if (
        bound != contact_upper_bound(sequence)
        or -score > bound
    ):
        raise AssertionError(
            f"Incorrect upper bound: {label}"
        )

    return {
        "contacts": -score,
        "upper_bound": bound,
        "wall": wall,
        "native_seconds": float(values[3]),
        "generated": int(values[8])
    }


def compare(
    repeats=2,
    seconds=0.5,
    per_length=2,
    seed=9351,
    tag="quick",
    width=300,
    lengths=(40, 60, 80)
):
    if (
        repeats < 1
        or seconds <= 0
        or per_length < 1
        or width < 1
    ):
        raise ValueError(
            "Invalid benchmark parameters"
        )

    for name, path in BINARY.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Compile {name} first: {path}"
            )

    rng = random.Random(seed)
    cases = []

    for n in lengths:
        for j in range(per_length):
            ph = (0.3, 0.5, 0.7)[j % 3]

            seq = "".join(
                "H" if rng.random() < ph else "P"
                for _ in range(n)
            )

            cases.append((f"n{n}_{j+1}", seq))

    outdir = (
        Path("results/optimized")
        / f"cpp_sparse_{tag}"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    gains = []

    for idx, (name, seq) in enumerate(cases):
        for trial in range(repeats):
            run_seed = 65000 + idx * 101 + trial

            methods = ["Original", "Sparse"]

            if (idx + trial) % 2:
                methods.reverse()

            for method in methods:
                r = launch(
                    method,
                    seq,
                    run_seed,
                    seconds,
                    width
                )

                rows.append({
                    "case": name,
                    "sequence": seq,
                    "length": len(seq),
                    "seed": run_seed,
                    "algorithm": method,
                    **r,
                    "achieved_pct": (
                        100 * r["contacts"]
                        / r["upper_bound"]
                        if r["upper_bound"]
                        else 100.0
                    ),
                    "overrun": int(
                        r["wall"] > seconds * 1.05
                    )
                })

        per_case = {
            method: mean(
                r["contacts"]
                for r in rows
                if (
                    r["case"] == name
                    and r["algorithm"] == method
                )
            )
            for method in BINARY
        }

        gain = (
            per_case["Sparse"]
            - per_case["Original"]
        )

        gains.append(gain)

        print(
            f"{name:7} "
            f"Original={per_case['Original']:6.2f} "
            f"Sparse={per_case['Sparse']:6.2f} "
            f"gain={gain:+.2f}",
            flush=True
        )

        with (
            outdir / "detailed.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(rows)

    wins = sum(g > 0 for g in gains)
    ties = sum(g == 0 for g in gains)
    losses = sum(g < 0 for g in gains)

    print(
        f"\nSparse vs Original: "
        f"{wins} wins / "
        f"{ties} ties / "
        f"{losses} losses"
    )

    for method in BINARY:
        subset = [
            r for r in rows
            if r["algorithm"] == method
        ]

        print(
            f"{method}: "
            f"upper_bound="
            f"{mean(r['achieved_pct'] for r in subset):.2f}% "
            f"wall="
            f"{mean(r['wall'] for r in subset):.3f}s "
            f"overruns="
            f"{sum(r['overrun'] for r in subset)}/{len(subset)} "
            f"generated="
            f"{mean(r['generated'] for r in subset):.0f}"
        )

    print(
        "Saved:",
        outdir / "detailed.csv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--repeats",
        type=int,
        default=2
    )
    p.add_argument(
        "--seconds",
        type=float,
        default=0.5
    )
    p.add_argument(
        "--per-length",
        type=int,
        default=2
    )
    p.add_argument(
        "--seed",
        type=int,
        default=9351
    )
    p.add_argument(
        "--tag",
        default="quick"
    )
    p.add_argument(
        "--width",
        type=int,
        default=300
    )
    p.add_argument(
        "--lengths",
        default="40,60,80"
    )

    a = p.parse_args()

    compare(
        a.repeats,
        a.seconds,
        a.per_length,
        a.seed,
        a.tag,
        a.width,
        tuple(
            int(x)
            for x in a.lengths.split(",")
        )
    )
