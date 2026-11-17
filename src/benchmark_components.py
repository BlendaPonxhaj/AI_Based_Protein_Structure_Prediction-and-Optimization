import argparse
import csv
import subprocess
import threading
import time

from pathlib import Path
from statistics import mean

import psutil
import matplotlib.pyplot as plt

from src.profile_stats import parse_stats
from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


ROOT = Path("src/native").resolve()

METHODS = (
    "BEAM",
    "EXACT",
    "REMC",
    "AHPFO",
    "ORIGINAL"
)

OUTPUT = Path(
    "results/optimized/component_comparison"
)

SOURCE = Path(
    "results/optimized/final_validation/detailed.csv"
)


def solve(method, seq, seed, seconds, reference):

    original = method == "ORIGINAL"

    binary = ROOT / (
        "hp_anchor.exe"
        if original
        else "hp_compare.exe"
    )

    command = [
        str(binary),
        seq,
        str(seed),
        "300",
        str(seconds * 0.95),
        "1000"
    ]

    if not original:
        command.append(method)

    start = time.perf_counter()

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    peak = 0
    stop = threading.Event()

    def monitor():

        nonlocal peak

        try:

            p = psutil.Process(process.pid)

            while not stop.is_set():

                info = p.memory_info()

                peak = max(
                    peak,
                    getattr(info, "peak_wset", None)
                    or info.rss
                )

                stop.wait(0.005)

        except psutil.Error:
            pass

    thread = threading.Thread(
        target=monitor,
        daemon=True
    )

    thread.start()

    try:

        stdout, stderr = process.communicate(
            timeout=seconds + 3
        )

    except subprocess.TimeoutExpired:

        process.kill()
        process.communicate()

        raise RuntimeError(
            f"{method}: execution timeout"
        )

    finally:

        wall = time.perf_counter() - start

        stop.set()
        thread.join()

    if process.returncode != 0:
        raise RuntimeError(stderr)

    lines = stdout.strip().splitlines()

    fields = next(
        line.split()
        for line in lines
        if line.startswith("RESULT ")
    )

    contacts = -int(fields[1])
    upper = int(fields[2])
    native = float(fields[3])

    coords_line = next(
        line.split()[1:]
        for line in lines
        if line.startswith("COORDS ")
    )

    coords = tuple(
        tuple(map(int, p.split(",")))
        for p in coords_line
    )

    protein = Protein(seq, coords)

    assert len(coords) == len(seq)
    assert is_valid(protein)
    assert energy(protein) == -contacts
    assert upper == contact_upper_bound(seq)

    cert = next(
        line.split()
        for line in lines
        if line.startswith("CERTIFICATE ")
    )

    status = cert[1]
    certified_upper = int(cert[2])

    assert status in ("OPTIMAL", "FEASIBLE")
    assert 0 <= contacts <= certified_upper <= upper

    if status == "OPTIMAL":
        assert contacts == certified_upper

    if reference is not None:
        assert reference <= certified_upper

    row = {
        "contacts": contacts,
        "energy": -contacts,
        "upper_bound": upper,
        "certified_upper": certified_upper,
        "status": status,
        "upper_ratio": (
            100 * contacts / upper
            if upper else 100.0
        ),
        "reference_ratio": (
            100 * contacts / reference
            if reference else None
        ),
        "wall_seconds": wall,
        "native_seconds": native,
        "peak_ram_mib": (
            peak / 1024**2
            if peak else None
        ),
        "overrun": int(wall > seconds),
        "valid_structure": 1
    }

    history = []

    if not original:

        stats = parse_stats(stdout)

        history = stats["convergence"]

        assert stats["contacts"] == contacts

        for phase in (
            "sparse",
            "anchor",
            "exact",
            "remc"
        ):

            for key, value in stats[phase].items():

                row[f"{phase}_{key}"] = value

        row["time_to_best"] = next(
            p["seconds"]
            for p in history
            if p["contacts"] == contacts
        )

        row["time_to_reference"] = next(
            (
                p["seconds"]
                for p in history
                if reference is not None
                and p["contacts"] >= reference
            ),
            None
        )

    else:

        row["time_to_best"] = None
        row["time_to_reference"] = None

    return row, history


def save_csv(path, rows):

    if not rows:
        return

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(traces, case):

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for method in METHODS:

        group = [
            r for r in traces
            if r["case"] == case
            and r["algorithm"] == method
            and r["repeat"] == 0
        ]

        if not group:
            continue

        ax.step(
            [r["seconds"] for r in group],
            [r["energy"] for r in group],
            where="post",
            linewidth=2,
            label=method
        )

    ax.set_xlabel("Native execution time (s)")
    ax.set_ylabel("Best energy")
    ax.set_title(f"Convergence comparison — {case}")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"convergence_{case}.png",
        dpi=200
    )

    plt.close(fig)


def plot_scalability(rows):

    holdout = [
        r for r in rows
        if r["dataset"] == "Holdout"
    ]

    lengths = sorted({
        r["length"]
        for r in holdout
    })

    metrics = [
        ("upper_ratio", "Upper bound ratio (%)"),
        ("wall_seconds", "Execution time (s)"),
        ("peak_ram_mib", "Peak RAM (MiB)")
    ]

    for field, label in metrics:

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        for method in METHODS:

            xs = []
            ys = []

            for n in lengths:

                values = [
                    r[field]
                    for r in holdout
                    if r["algorithm"] == method
                    and r["length"] == n
                    and r[field] is not None
                ]

                if values:

                    xs.append(n)
                    ys.append(mean(values))

            if xs:

                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    label=method
                )

        ax.set_xlabel("Protein length")
        ax.set_ylabel(label)
        ax.set_title(label + " by protein length")
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            OUTPUT / f"scalability_{field}.png",
            dpi=200
        )

        plt.close(fig)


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
        default=2
    )

    parser.add_argument(
        "--full",
        action="store_true"
    )

    args = parser.parse_args()

    if not 0 < args.seconds <= 600:
        parser.error("Invalid time budget")

    if args.repeats < 1:
        parser.error("Invalid repetitions")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    with SOURCE.open(encoding="utf-8") as f:

        previous = list(csv.DictReader(f))

    selected = {
        "S1-1",
        "S1-4",
        "S1-8",
        "S1-10",
        "n20_3",
        "n30_2",
        "n48_2",
        "n64_2",
        "n85_2",
        "n120_3"
    }

    cases = {}

    for row in previous:

        if row["algorithm"] != "AHPFO":
            continue

        if (
            not args.full
            and row["case"] not in selected
        ):
            continue

        key = (
            row["dataset"],
            row["case"]
        )

        cases.setdefault(key, row)

    rows = []
    traces = []

    print(
        "CASE       BEAM   EXACT   REMC   "
        "AHPFO   ORIGINAL"
    )

    for i, ((dataset, case), item) in enumerate(
        cases.items()
    ):

        seq = item["sequence"]

        reference = (
            int(item["reference"])
            if item["reference"] else None
        )

        scores = {
            method: []
            for method in METHODS
        }

        for rep in range(args.repeats):

            seed = 862731 + i * 100 + rep

            order = list(METHODS)

            shift = (i + rep) % len(order)

            order = order[shift:] + order[:shift]

            pair = {}

            for method in order:

                result, history = solve(
                    method,
                    seq,
                    seed,
                    args.seconds,
                    reference
                )

                pair[method] = result

                scores[method].append(
                    result["contacts"]
                )

                metadata = {
                    "dataset": dataset,
                    "case": case,
                    "sequence": seq,
                    "length": len(seq),
                    "repeat": rep,
                    "seed": seed,
                    "algorithm": method,
                    "reference": reference
                }

                rows.append({
                    **metadata,
                    **result
                })

                for point in history:

                    traces.append({
                        **metadata,
                        **point
                    })

            best = max(
                r["contacts"]
                for r in pair.values()
            )

            assert all(
                best <= r["certified_upper"]
                for r in pair.values()
            )

        print(
            f"{case:10} "
            + " ".join(
                f"{mean(scores[m]):7.2f}"
                for m in METHODS
            ),
            flush=True
        )

        save_csv(
            OUTPUT / "detailed.csv",
            rows
        )

        save_csv(
            OUTPUT / "convergence.csv",
            traces
        )

    print("\nOVERALL RESULTS")

    for method in METHODS:

        group = [
            r for r in rows
            if r["algorithm"] == method
        ]

        ram = [
            r["peak_ram_mib"]
            for r in group
            if r["peak_ram_mib"] is not None
        ]

        best_times = [
            r["time_to_best"]
            for r in group
            if r["time_to_best"] is not None
        ]

        references = [
            r["reference_ratio"]
            for r in group
            if r["reference_ratio"] is not None
        ]

        print("\nAlgorithm:", method)

        print(
            "Upper ratio:",
            f"{mean(r['upper_ratio'] for r in group):.2f}%"
        )

        print(
            "Mean wall:",
            f"{mean(r['wall_seconds'] for r in group):.4f}s"
        )

        print(
            "Max wall:",
            f"{max(r['wall_seconds'] for r in group):.4f}s"
        )

        print(
            "Mean peak RAM:",
            f"{mean(ram):.2f} MiB"
            if ram else "N/A"
        )

        print(
            "Max peak RAM:",
            f"{max(ram):.2f} MiB"
            if ram else "N/A"
        )

        print(
            "Time to own best:",
            f"{mean(best_times):.4f}s"
            if best_times else "N/A"
        )

        print(
            "Reference ratio:",
            f"{mean(references):.2f}%"
            if references else "N/A"
        )

        print(
            "Optimal:",
            sum(
                r["status"] == "OPTIMAL"
                for r in group
            ),
            "/", len(group)
        )

        print(
            "Overruns:",
            sum(r["overrun"] for r in group)
        )

        print(
            "Valid:",
            sum(r["valid_structure"] for r in group),
            "/", len(group)
        )

    for case in {r["case"] for r in traces}:
        plot_convergence(traces, case)

    plot_scalability(rows)

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()