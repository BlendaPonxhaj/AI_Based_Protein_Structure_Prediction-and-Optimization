
import argparse
import csv
import random

from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

from src.algorithms.ahpfo import run, METHODS
from src.benchmark_literature import CASES
from src.minwalk_bound import minwalk_upper_bound
from src.validation import is_valid
from src.energy import energy


OUTPUT = Path("results/optimized/unified_final")

ALGORITHMS = (
    "AHPFO",
    "AHPFO_MW_BOUND",
    "AHPFO_MW_EXPOSED",
    "AHPFO_MW_CORE",
    "AHPFO_MW_BEAM",
    "AHPFO_MW_ADAPTIVE",
    "AHPFO_MW_INCREMENTAL",
    "BEAM",
    "EXACT",
    "REMC",
)

LENGTHS = (
    10, 20, 30, 40, 50,
    60, 80, 100, 150, 200
)

DENSITIES = (0.3, 0.5, 0.7)


def generate_cases():

    cases = [
        ("Literature", name, sequence, reference)
        for name, length, reference, sequence
        in CASES
    ]

    rng = random.Random(2026)

    for n in LENGTHS:

        for density in DENSITIES:

            h_count = round(n * density)

            residues = (
                ["H"] * h_count
                + ["P"] * (n - h_count)
            )

            rng.shuffle(residues)

            sequence = "".join(residues)

            cases.append((
                "Synthetic",
                f"N{n}_H{int(density * 100)}",
                sequence,
                None
            ))

    return cases


def ratio(value, bound):

    return (
        100.0 * value / bound
        if bound > 0
        else 100.0
    )


def write_csv(path, rows):

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys):

    groups = defaultdict(list)

    for row in rows:

        key = tuple(row[k] for k in keys)

        groups[key].append(row)

    summaries = []

    for key, values in groups.items():

        contacts = [
            r["contacts"] for r in values
        ]

        runtimes = [
            r["wall_seconds"] for r in values
        ]

        memories = [
            r["peak_ram_mib"] for r in values
            if r["peak_ram_mib"] is not None
        ]

        references = [
            r["reference_ratio"] for r in values
            if r["reference_ratio"] is not None
        ]

        summary = dict(zip(keys, key))

        summary.update({

            "runs": len(values),

            "mean_contacts": mean(contacts),

            "best_contacts": max(contacts),

            "mean_common_ratio": mean(
                r["common_ratio"] for r in values
            ),

            "mean_certified_ratio": mean(
                r["certified_ratio"] for r in values
            ),

            "mean_certified_gap": mean(
                r["certified_gap"] for r in values
            ),

            "mean_reference_ratio": (
                mean(references)
                if references else None
            ),

            "optimal_count": sum(
                r["optimal"] for r in values
            ),

            "optimal_rate": 100 * mean(
                r["optimal"] for r in values
            ),

            "validity_rate": 100 * mean(
                r["valid"] for r in values
            ),

            "mean_exact_nodes": mean(
                r["exact_nodes"] for r in values
            ),

            "mean_runtime": mean(runtimes),

            "std_runtime": (
                stdev(runtimes)
                if len(runtimes) > 1
                else 0
            ),

            "mean_peak_ram": (
                mean(memories)
                if memories else None
            ),

            "budget_overruns": sum(
                r["budget_overrun"]
                for r in values
            )
        })

        summaries.append(summary)

    return summaries


def benchmark(seconds, repeats, width, cohort):

    missing = set(ALGORITHMS) - set(METHODS)

    if missing:

        raise RuntimeError(
            f"Missing algorithms: {sorted(missing)}"
        )

    cases = generate_cases()

    if cohort != "all":

        cases = [
            case for case in cases
            if case[0].lower() == cohort
        ]

    rows = []

    output = OUTPUT / (
        f"{cohort}_{seconds:g}s_"
        f"{repeats}seeds_w{width}"
    )

    total = (
        len(cases)
        * len(ALGORITHMS)
        * repeats
    )

    completed = 0

    for group, name, sequence, reference in cases:

        n = len(sequence)

        common_upper = minwalk_upper_bound(
            sequence
        )

        print(
            f"\n{name} | n={n} | "
            f"Common UB={common_upper}",
            flush=True
        )

        for seed in range(1, repeats + 1):

            methods = list(ALGORITHMS)

            # Alternate execution order.

            if seed % 2 == 0:
                methods.reverse()

            for method in methods:

                result = run(
                    sequence=sequence,
                    seed=seed,
                    beam_width=width,
                    seconds=seconds,
                    algorithm=method
                )

                valid = is_valid(result.protein)

                if not valid:

                    raise RuntimeError(
                        f"Invalid structure: {method}"
                    )

                if energy(result.protein) != -result.contacts:

                    raise RuntimeError(
                        f"Energy mismatch: {method}"
                    )

                if not (
                    result.contacts <= common_upper
                ):

                    raise RuntimeError(
                        f"Common bound violated: {name}"
                    )

                certified_upper = result.certified_upper

                row = {

                    "cohort": group,
                    "case": name,
                    "sequence": sequence,
                    "length": n,

                    "h_density": (
                        sequence.count("H") / n
                    ),

                    "algorithm": method,
                    "seed": seed,
                    "budget": seconds,
                    "beam_width": width,

                    "contacts": result.contacts,
                    "energy": result.energy,

                    "common_upper": common_upper,

                    "common_ratio": ratio(
                        result.contacts,
                        common_upper
                    ),

                    "certified_upper": certified_upper,

                    "certified_ratio": ratio(
                        result.contacts,
                        certified_upper
                    ),

                    "certified_gap": (
                        certified_upper
                        - result.contacts
                    ),

                    "reference": reference,

                    "reference_ratio": (
                        ratio(result.contacts, reference)
                        if reference is not None
                        else None
                    ),

                    "optimal": int(result.optimal),

                    "valid": int(valid),

                    "exact_nodes": result.exact_nodes,

                    "wall_seconds": result.wall_seconds,

                    "native_seconds": result.native_seconds,

                    "peak_ram_mib": result.peak_ram_mib,

                    "budget_overrun": int(
                        result.wall_seconds > seconds
                    )
                }

                rows.append(row)

                completed += 1

                print(
                    f"[{completed}/{total}] "
                    f"{method:24s} "
                    f"seed={seed:2d} "
                    f"E={result.energy:6.1f} "
                    f"ratio={row['common_ratio']:6.2f}% "
                    f"time={result.wall_seconds:.4f}s",
                    flush=True
                )

        # Save progress after every sequence.

        write_csv(
            output / "detailed.csv",
            rows
        )

    summary = summarize(
        rows,
        ("cohort", "algorithm")
    )

    write_csv(
        output / "summary.csv",
        summary
    )

    write_csv(
        output / "by_length.csv",
        summarize(
            rows,
            ("cohort", "length", "algorithm")
        )
    )

    write_csv(
        output / "by_case.csv",
        summarize(
            rows,
            ("cohort", "case", "algorithm")
        )
    )

    print("\nFINAL RESULTS")

    for row in summary:

        print()

        for key, value in row.items():
            print(f"{key}: {value}")

    print(f"\nResults saved in: {output}")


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
        default=10
    )

    parser.add_argument(
        "--width",
        type=int,
        default=300
    )

    parser.add_argument(
        "--cohort",
        choices=(
            "all",
            "literature",
            "synthetic"
        ),
        default="all"
    )

    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be positive")

    benchmark(
        seconds=args.seconds,
        repeats=args.repeats,
        width=args.width,
        cohort=args.cohort
    )


if __name__ == "__main__":
    main()
