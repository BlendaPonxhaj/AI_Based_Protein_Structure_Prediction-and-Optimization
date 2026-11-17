
"""Benchmark for 2D HP Protein Folding using C++ Sparse.

Measures:
- Contacts H-H
- Upper Bound and gap
- Execution time
- Memory usage
- Branch and Bound pruning
- Proven optimal solutions
"""

from __future__ import annotations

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


try:
    import psutil
except ImportError:
    psutil = None


ROOT = Path(__file__).resolve().parents[1]

BIN = ROOT / "src" / "native" / (
    "beam_hp_sparse.exe"
    if sys.platform == "win32"
    else "beam_hp_sparse"
)


def run_case(
    seq: str,
    seed: int,
    width: int,
    seconds: float,
    reserve: float
):
    command = [
        str(BIN.resolve()),
        seq,
        str(seed),
        str(width),
        str(seconds * (1.0 - reserve)),
        "1000"
    ]

    started = time.perf_counter()

    p = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    peak_rss = None
    process = None

    if psutil:
        try:
            process = psutil.Process(p.pid)
        except psutil.Error:
            pass

    # Monitor execution and memory.
    while p.poll() is None:

        if process is not None:
            try:
                info = process.memory_info()

                rss = (
                    getattr(info, "peak_wset", None)
                    or info.rss
                )

                peak_rss = max(
                    peak_rss or 0,
                    rss
                )

            except psutil.Error:
                pass

        if time.perf_counter() - started > seconds + 3.0:
            p.kill()
            p.communicate()

            raise TimeoutError(
                "Solver exceeded its safety timeout"
            )

        time.sleep(0.005)

    stdout, stderr = p.communicate()

    wall = time.perf_counter() - started

    if p.returncode != 0:
        raise RuntimeError(
            f"C++ exit {p.returncode}: {stderr}"
        )

    lines = stdout.strip().splitlines()

    if (
        len(lines) != 2
        or not lines[0].startswith("RESULT ")
        or not lines[1].startswith("COORDS ")
    ):
        raise RuntimeError(
            f"Unexpected solver output: {stdout[:300]!r}"
        )

    fields = lines[0].split()[1:]

    if len(fields) != 14:
        raise RuntimeError(
            f"Expected 14 result fields, got {len(fields)}"
        )

    e = int(fields[0])
    ub = int(fields[1])

    coords = tuple(
        tuple(map(int, point.split(",")))
        for point in lines[1].split()[1:]
    )

    protein = Protein(seq, coords)

    # Validate the protein structure and energy.
    if not is_valid(protein) or energy(protein) != e:
        raise AssertionError(
            f"Invalid or wrong-energy fold for seed {seed}"
        )

    if (
        ub != contact_upper_bound(seq)
        or -e > ub
    ):
        raise AssertionError(
            "C++ upper bound differs from Python or was violated"
        )

    contacts = -e

    return {
        "contacts": contacts,
        "upper_bound": ub,
        "gap_contacts": ub - contacts,

        "ratio_pct": (
            100.0 * contacts / ub
            if ub else 100.0
        ),

        "bound_hit": int(contacts == ub),

        "wall_s": round(wall, 6),
        "native_s": float(fields[2]),

        "overrun": int(wall > seconds),

        "peak_ram_mb": (
            round(peak_rss / (1024 * 1024), 2)
            if peak_rss else ""
        ),

        "restarts": int(fields[3]),
        "generated": int(fields[7]),
        "bb_pruned": int(fields[12])
    }


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--lengths",
        default="20,40,60,80,100,120"
    )

    ap.add_argument(
        "--per-length",
        type=int,
        default=3
    )

    ap.add_argument(
        "--repeats",
        type=int,
        default=2
    )

    ap.add_argument(
        "--seconds",
        type=float,
        default=2.0
    )

    ap.add_argument(
        "--width",
        type=int,
        default=300
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=864291
    )

    ap.add_argument(
        "--reserve",
        type=float,
        default=0.05
    )

    ap.add_argument(
        "--tag",
        default="report"
    )

    a = ap.parse_args()

    lengths = [
        int(v)
        for v in a.lengths.split(",")
    ]

    if (
        not lengths
        or any(not (3 <= n <= 200) for n in lengths)
        or a.per_length < 1
        or a.repeats < 1
        or a.seconds <= 0.05
        or a.width < 1
        or not (0 < a.reserve < 0.5)
        or not a.tag.isidentifier()
    ):
        ap.error("Invalid benchmark arguments")

    if not BIN.is_file():
        ap.error(
            f"Missing C++ executable: {BIN}"
        )

    out = (
        ROOT
        / "results"
        / "optimized"
        / ("efficiency_" + a.tag)
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = out / "detailed.csv"

    rng = random.Random(a.seed)

    rows = []

    for n in lengths:
        for j in range(a.per_length):

            density = (0.30, 0.50, 0.70)[j % 3]

            seq = "".join(
                "H" if rng.random() < density else "P"
                for _ in range(n)
            )

            case = f"n{n}_{j+1}"

            fold_scores = []

            for rep in range(a.repeats):

                seed = (
                    a.seed
                    + n * 1009
                    + j * 101
                    + rep
                )

                result = run_case(
                    seq,
                    seed,
                    a.width,
                    a.seconds,
                    a.reserve
                )

                fold_scores.append(
                    result["contacts"]
                )

                rows.append({
                    "case": case,
                    "sequence": seq,
                    "length": n,
                    "h_density": density,
                    "seed": seed,
                    "algorithm": "CppSparse",
                    **result
                })

            # Save intermediate results.
            with csv_path.open(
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

            ub = contact_upper_bound(seq)

            print(
                f"{case:7} "
                f"UB={ub:3} "
                f"best={max(fold_scores):3} "
                f"mean={mean(fold_scores):5.2f} "
                f"gap={ub-mean(fold_scores):5.2f}",
                flush=True
            )

    # Overall benchmark statistics.
    ratio = mean(
        row["ratio_pct"]
        for row in rows
    )

    avg_gap = mean(
        row["gap_contacts"]
        for row in rows
    )

    avg_wall = mean(
        row["wall_s"]
        for row in rows
    )

    overruns = sum(
        row["overrun"]
        for row in rows
    )

    peak = [
        row["peak_ram_mb"]
        for row in rows
        if row["peak_ram_mb"] != ""
    ]

    bound_hits = sum(
        row["bound_hit"]
        for row in rows
    )

    print(
        f"\nTOTAL runs={len(rows)}, "
        f"ratio={ratio:.2f}%, "
        f"mean_gap={avg_gap:.2f}, "
        f"mean_wall={avg_wall:.3f}s, "
        f"overruns={overruns}/{len(rows)}, "
        f"bound_hits={bound_hits}/{len(rows)}, "
        f"peak_ram_max="
        f"{max(peak) if peak else 'N/A'} MB"
    )

    print(
        f"Saved: {csv_path.relative_to(ROOT)}"
    )

    if psutil is None:
        print(
            "Memory metric unavailable. "
            "Install psutil using: "
            "python -m pip install psutil"
        )

    # Generate a Markdown report.
    report = [
        "# Evaluation of C++ Sparse Beam + Branch-and-Bound",
        "",

        (
            f"- Runs: {len(rows)} "
            f"({len(lengths)} lengths, "
            f"{a.per_length} sequences/length, "
            f"{a.repeats} repeats)"
        ),

        (
            f"- Width: {a.width}; "
            f"nominal wall-time allowance: {a.seconds}s; "
            f"native budget: "
            f"{a.seconds*(1-a.reserve):.3f}s"
        ),

        (
            f"- Average contact-to-upper-bound ratio: "
            f"**{ratio:.2f}%**"
        ),

        (
            f"- Average gap to parity upper bound: "
            f"**{avg_gap:.2f} contacts**"
        ),

        (
            f"- Average wall time: **{avg_wall:.3f}s**; "
            f"overruns: **{overruns}/{len(rows)}**"
        ),

        (
            f"- Bound hits (certified optimum): "
            f"**{bound_hits}/{len(rows)}**"
        ),

        (
            f"- Maximum observed process RAM: "
            f"**{max(peak) if peak else 'not measured'} MB**"
        ),

        "",

        (
            "The parity upper bound is not always achievable. "
            "A nonzero gap does not prove suboptimality."
        ),

        (
            "The search uses Beam truncation; "
            "it is not an exact optimization algorithm."
        ),

        (
            "A bound hit certifies optimum only if the "
            "upper bound and energy implementations are correct."
        ),

        (
            "Peak RAM is sampled process working-set memory, "
            "not an exact allocation bound."
        ),

        (
            "Randomly generated sequences are not a "
            "replacement for standard literature benchmarks."
        ),

        "",
        "## By sequence length",
        "",

        (
            "| N | Ratio to UB | Mean gap | "
            "Mean wall time | Bound hits / runs |"
        ),

        "|---:|---:|---:|---:|---:|",
    ]

    for n in lengths:

        sample = [
            r for r in rows
            if r["length"] == n
        ]

        report.append(
            f"| {n} | "
            f"{mean(r['ratio_pct'] for r in sample):.2f}% | "
            f"{mean(r['gap_contacts'] for r in sample):.2f} | "
            f"{mean(r['wall_s'] for r in sample):.3f}s | "
            f"{sum(r['bound_hit'] for r in sample)}/{len(sample)} |"
        )

    summary_path = out / "summary.md"

    summary_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    print(
        f"Summary: {summary_path.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
