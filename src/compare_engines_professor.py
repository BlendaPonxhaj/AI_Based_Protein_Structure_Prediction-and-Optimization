
"""Compare Python Fast, C++ Original and C++ Sparse.

Uses the SAME sequences and seeds saved by benchmark_efficiency.

Quick:
python -m src.compare_engines_professor --seconds 0.4 --repeats 1 --lengths 40,80 --tag smoke

Final:
python -m src.compare_engines_professor --seconds 2.0 --repeats 3 --tag final
"""

import argparse
import csv
import inspect
import random
import subprocess
import sys
import time

from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.algorithms.beam_bound_fast import run as fast_run
from src.algorithms.beam_search import contact_upper_bound
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "results"
    / "optimized"
    / "efficiency_professor"
    / "detailed.csv"
)

EXT = ".exe" if sys.platform == "win32" else ""

NATIVE = ROOT / "src" / "native"

BINARIES = {
    "CppOriginal": NATIVE / ("beam_hp" + EXT),
    "CppSparse": NATIVE / ("beam_hp_sparse" + EXT),
}

METHODS = (
    "PythonFast",
    "CppOriginal",
    "CppSparse",
)


def load_cases(path, lengths, repeats):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing saved benchmark: {path}"
        )

    cases = {}
    seeds = defaultdict(list)

    with path.open(
        newline="",
        encoding="utf-8"
    ) as handle:

        for row in csv.DictReader(handle):

            name = row["case"]
            seq = row["sequence"]
            n = len(seq)

            if n not in lengths:
                continue

            expected_ub = int(row["upper_bound"])

            if expected_ub != contact_upper_bound(seq):
                raise AssertionError(
                    f"Upper bound mismatch: {name}"
                )

            if name in cases and cases[name] != seq:
                raise AssertionError(
                    f"Inconsistent sequence: {name}"
                )

            cases[name] = seq

            seed = int(row["seed"])

            if seed not in seeds[name]:
                seeds[name].append(seed)

    if not cases:
        raise ValueError(
            "No matching sequences in saved CSV"
        )

    for name in cases:
        if len(seeds[name]) < repeats:
            raise ValueError(
                f"Need {repeats} seeds for {name}, "
                f"found {len(seeds[name])}"
            )

    return [
        (name, seq, seeds[name][:repeats])
        for name, seq in cases.items()
    ]


def verify(seq, score, ub, coords, label):
    protein = Protein(
        seq,
        tuple(coords)
    )

    if (
        not is_valid(protein)
        or energy(protein) != score
    ):
        raise AssertionError(
            f"Invalid structure: {label}"
        )

    if (
        ub != contact_upper_bound(seq)
        or -score > ub
    ):
        raise AssertionError(
            f"Incorrect upper bound: {label}"
        )

    return -score


def solve_cpp(label, seq, seed, width, budget):
    command = [
        str(BINARIES[label].resolve()),
        seq,
        str(seed),
        str(width),
        str(budget),
        "1000",
    ]

    start = time.perf_counter()

    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=budget + 3,
        check=True,
    )

    wall = time.perf_counter() - start

    lines = proc.stdout.strip().splitlines()

    if (
        len(lines) != 2
        or not lines[0].startswith("RESULT ")
        or not lines[1].startswith("COORDS ")
    ):
        raise RuntimeError(
            f"Unexpected output from {label}"
        )

    result = lines[0].split()[1:]

    if len(result) != 14:
        raise RuntimeError(
            f"Bad C++ output fields: {label}"
        )

    score = int(result[0])
    ub = int(result[1])

    coords = tuple(
        tuple(map(int, point.split(",")))
        for point in lines[1].split()[1:]
    )

    contacts = verify(
        seq,
        score,
        ub,
        coords,
        label
    )

    return (
        contacts,
        ub,
        wall,
        float(result[2]),
        int(result[7])
    )


def solve_python(seq, seed, width, budget):

    kwargs = {
        "seed": seed,
        "beam_width": width,
        "time_budget_s": budget,
    }

    params = inspect.signature(
        fast_run
    ).parameters

    if "restarts" in params:
        kwargs["restarts"] = 1000

    elif "max_restarts" in params:
        kwargs["max_restarts"] = 1000

    start = time.perf_counter()

    result = fast_run(
        seq,
        **kwargs
    )

    wall = time.perf_counter() - start

    score = int(result.energy)
    ub = int(result.upper_bound_contacts)

    contacts = verify(
        seq,
        score,
        ub,
        result.protein.coords,
        "PythonFast"
    )

    generated = getattr(
        result,
        "generated",
        None
    )

    return (
        contacts,
        ub,
        wall,
        float(getattr(result, "seconds", wall)),
        generated
    )


def write_csv(filepath, rows):

    with filepath.open(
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


def summarize(rows, cases, output):

    print(
        "\nOVERALL RESULTS"
    )

    summary = [
        "# Direct Engine Comparison",
        "",
        "All algorithms were rerun using identical "
        "sequences, seeds and time allowances.",
        "",
        "| Algorithm | Ratio to UB | Mean gap | Mean wall | Overruns |",
        "|---|---:|---:|---:|---:|",
    ]

    for label in METHODS:

        group = [
            r for r in rows
            if r["algorithm"] == label
        ]

        ratio = mean(
            r["ratio_pct"]
            for r in group
        )

        gap = mean(
            r["gap_contacts"]
            for r in group
        )

        wall = mean(
            r["wall_s"]
            for r in group
        )

        over = sum(
            r["overrun"]
            for r in group
        )

        print(
            f"{label:12} "
            f"ratio={ratio:6.2f}% "
            f"gap={gap:5.2f} "
            f"wall={wall:5.3f}s "
            f"overruns={over}/{len(group)}"
        )

        summary.append(
            f"| {label} | {ratio:.2f}% | "
            f"{gap:.2f} | {wall:.3f}s | "
            f"{over}/{len(group)} |"
        )

    print(
        "\nCppSparse vs other engines "
        "(per-sequence mean contacts)"
    )

    summary += [
        "",
        "## C++ Sparse versus baselines",
        "",
    ]

    for label in ("PythonFast", "CppOriginal"):

        gains = []

        for name, _, _ in cases:

            sparse = mean(
                r["contacts"]
                for r in rows
                if (
                    r["case"] == name
                    and r["algorithm"] == "CppSparse"
                )
            )

            base = mean(
                r["contacts"]
                for r in rows
                if (
                    r["case"] == name
                    and r["algorithm"] == label
                )
            )

            gains.append(
                sparse - base
            )

        wins = sum(g > 0 for g in gains)
        ties = sum(g == 0 for g in gains)
        losses = sum(g < 0 for g in gains)

        print(
            f"vs {label:11} "
            f"{wins} wins / "
            f"{ties} ties / "
            f"{losses} losses"
        )

        summary.append(
            f"- Against {label}: "
            f"{wins} wins, {ties} ties, "
            f"{losses} losses."
        )

    summary += [
        "",
        "## Results by sequence length",
        "",
        "| N | Python Fast | C++ Original | C++ Sparse |",
        "|---:|---:|---:|---:|",
    ]

    for n in sorted({
        r["length"] for r in rows
    }):

        by_alg = []

        for label in METHODS:

            subset = [
                r for r in rows
                if (
                    r["length"] == n
                    and r["algorithm"] == label
                )
            ]

            by_alg.append(
                mean(
                    r["ratio_pct"]
                    for r in subset
                )
            )

        print(
            f"N={n:3} "
            f"PythonFast={by_alg[0]:6.2f}% "
            f"CppOriginal={by_alg[1]:6.2f}% "
            f"CppSparse={by_alg[2]:6.2f}%"
        )

        summary.append(
            f"| {n} | "
            f"{by_alg[0]:.2f}% | "
            f"{by_alg[1]:.2f}% | "
            f"{by_alg[2]:.2f}% |"
        )

    summary += [
        "",
        "## Notes",
        "",
        "- All three algorithms are heuristic beam searches.",
        "- Reaching a valid upper bound proves optimality.",
        "- A nonzero gap does not prove suboptimality.",
        "- Each algorithm receives a separate time budget.",
        "- C++ execution time includes subprocess startup.",
        "- Python is timed inside the running interpreter.",
        "- Numeric seeds do not imply identical random paths.",
        "- Deadlines are soft; overruns are recorded.",
        "- These are development sequences, not a new holdout.",
        "- RAM is evaluated separately.",
    ]

    report_path = output / "summary.md"

    report_path.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        default=SOURCE
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--reserve",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--lengths",
        default="20,40,60,80,100,120"
    )

    parser.add_argument(
        "--width",
        type=int,
        default=300
    )

    parser.add_argument(
        "--tag",
        default="final"
    )

    args = parser.parse_args()

    if (
        args.seconds <= 0.1
        or not (0 < args.reserve < 0.5)
        or args.repeats < 1
        or args.width < 1
        or not args.tag.isidentifier()
    ):
        parser.error(
            "Invalid benchmark arguments"
        )

    try:
        lengths = {
            int(v.strip())
            for v in args.lengths.split(",")
        }

    except ValueError:
        parser.error(
            "Invalid --lengths"
        )

    if not lengths:
        parser.error(
            "Empty --lengths"
        )

    for label, binary in BINARIES.items():

        if not binary.is_file():
            parser.error(
                f"Missing C++ executable "
                f"({label}): {binary}"
            )

    cases = load_cases(
        args.source,
        lengths,
        args.repeats
    )

    output = (
        ROOT
        / "results"
        / "optimized"
        / ("engine_comparison_" + args.tag)
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    path = output / "detailed.csv"

    native_budget = (
        args.seconds * (1 - args.reserve)
    )

    rows = []

    for case, seq, seeds in cases:

        scores = defaultdict(list)

        for seed in seeds:

            order = list(METHODS)

            random.Random(
                seed + 812
            ).shuffle(order)

            for label in order:

                if label == "PythonFast":

                    result = solve_python(
                        seq,
                        seed,
                        args.width,
                        native_budget
                    )

                else:

                    result = solve_cpp(
                        label,
                        seq,
                        seed,
                        args.width,
                        native_budget
                    )

                (
                    contacts,
                    bound,
                    wall,
                    internal,
                    generated
                ) = result

                rows.append({
                    "case": case,
                    "sequence": seq,
                    "length": len(seq),
                    "seed": seed,
                    "algorithm": label,
                    "contacts": contacts,
                    "upper_bound": bound,
                    "gap_contacts": bound - contacts,
                    "ratio_pct": (
                        100 * contacts / bound
                        if bound else 100.0
                    ),
                    "wall_s": round(wall, 6),
                    "internal_s": round(internal, 6),
                    "generated": (
                        generated
                        if generated is not None
                        else ""
                    ),
                    "overrun": int(
                        wall > args.seconds
                    ),
                })

                scores[label].append(
                    contacts
                )

                write_csv(
                    path,
                    rows
                )

        print(
            f"{case:7} "
            f"UB={contact_upper_bound(seq):3} "
            + " ".join(
                f"{label}="
                f"{mean(scores[label]):5.2f}"
                for label in METHODS
            ),
            flush=True
        )

    summarize(
        rows,
        cases,
        output
    )

    print(
        f"\nCSV: {path.relative_to(ROOT)}"
    )

    print(
        f"Report: "
        f"{(output / 'summary.md').relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
