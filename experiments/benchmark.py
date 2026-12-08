
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from experiments.benchmark_literature import CASES
from src.algorithms.solver import METHODS, solve
from src.energy import energy
from src.minwalk_bound import minwalk_upper_bound
from src.protein import is_valid


def peak_ram_mib():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024**2

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return peak / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def worker(sequence, method, seconds, width, seed):
    result = solve(
        sequence,
        method,
        float(seconds),
        int(width),
        int(seed)
    )

    peak = peak_ram_mib()
    valid = is_valid(result.protein)

    if not valid or energy(result.protein) != result.energy:
        raise RuntimeError("Invalid result")

    upper = minwalk_upper_bound(sequence)

    if not 0 <= result.contacts <= result.certified_upper <= upper:
        raise RuntimeError("Inconsistent bounds")

    stats = result.stats

    if stats["generated"] != stats["valid"] + stats["invalid"]:
        raise RuntimeError("Inconsistent candidate statistics")

    reduction = result.search_reduction_pct

    if reduction is not None and not 0 <= reduction <= 100:
        raise RuntimeError("Invalid search reduction percentage")

    return {
        "contacts": result.contacts,
        "energy": result.energy,
        "runtime_s": result.seconds,
        "peak_ram_mib": peak,
        "upper_bound": upper,
        "certified_upper": result.certified_upper,
        "bound_ratio": result.contacts / upper if upper else 1.0,
        "optimal": result.optimal,
        "valid_structure": valid,
        **stats,
        "search_reduction_pct": reduction,
        "time_to_best_s": result.time_to_best_s,
        "convergence": result.convergence
    }


def build_cases():
    # Literature benchmark sequences.
    for name, n, reference, sequence in CASES:
        yield "literature", name, sequence, reference

    # Synthetic benchmark sequences.
    rng = random.Random(2026)

    for n in (10, 20, 40, 80, 100, 200):
        for density in (30, 50, 70):
            h = round(n * density / 100)

            residues = list("H" * h + "P" * (n - h))

            rng.shuffle(residues)

            yield (
                "synthetic",
                f"N{n}_H{density}",
                "".join(residues),
                None
            )


def main():
    import pandas as pd

    parser = argparse.ArgumentParser()

    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--width", type=int, default=100)

    args = parser.parse_args()

    if not 0 < args.seconds <= 60 or args.repeats < 1 or args.width < 1:
        parser.error("Invalid benchmark parameters")

    output = (
        Path("results/final")
        / f"{args.seconds:g}s_{args.repeats}seeds_w{args.width}"
    )

    output.mkdir(parents=True, exist_ok=True)

    rows = []
    traces = []

    cases = list(build_cases())

    total_runs = len(cases) * len(METHODS) * args.repeats
    completed = 0

    for cohort, name, sequence, reference in cases:

        for seed in range(1, args.repeats + 1):

            methods = METHODS if seed % 2 else METHODS[::-1]

            for method in methods:

                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "experiments.benchmark",
                        "--worker",
                        sequence,
                        method,
                        str(args.seconds),
                        str(args.width),
                        str(seed)
                    ],
                    capture_output=True,
                    text=True,
                    check=True
                )

                result = json.loads(process.stdout)
                convergence = result.pop("convergence")

                info = {
                    "cohort": cohort,
                    "case": name,
                    "sequence": sequence,
                    "length": len(sequence),
                    "h_density": sequence.count("H") / len(sequence),
                    "algorithm": method,
                    "seed": seed,
                    "budget_s": args.seconds,
                    "beam_width": args.width,
                    "reference": reference
                }

                rows.append({
                    **info,
                    **result,
                    "reference_ratio": (
                        result["contacts"] / reference
                        if reference else None
                    )
                })

                traces.extend(
                    {
                        **info,
                        "seconds": t,
                        "contacts": c,
                        "energy": -c
                    }
                    for t, c in convergence
                )

                completed += 1

                print(
                    f"[{completed}/{total_runs}]",
                    name,
                    seed,
                    method,
                    "contacts =",
                    result["contacts"],
                    flush=True
                )

        pd.DataFrame(rows).to_csv(
            output / "detailed.csv",
            index=False
        )

        pd.DataFrame(traces).to_csv(
            output / "convergence.csv",
            index=False
        )

    detailed = pd.DataFrame(rows)

    metrics = [
        "contacts",
        "energy",
        "runtime_s",
        "peak_ram_mib",
        "bound_ratio",
        "reference_ratio",
        "nodes",
        "generated",
        "valid",
        "invalid",
        "pruned",
        "discarded",
        "symmetry",
        "complete",
        "local_attempts",
        "local_improvements",
        "search_candidates",
        "search_reduction_pct",
        "time_to_best_s",
        "optimal",
        "exchange_attempts",
        "exchange_accepted"
    ]

    summary = detailed.groupby(
        ["cohort", "algorithm"]
    )[metrics].mean()

    by_length = detailed.groupby(
        ["cohort", "length", "algorithm"]
    )[metrics].mean()

    summary.to_csv(output / "summary.csv")
    by_length.to_csv(output / "by_length.csv")

    print("\nBENCHMARK SUMMARY\n")

    print(summary[[
        "contacts",
        "runtime_s",
        "peak_ram_mib",
        "bound_ratio",
        "reference_ratio",
        "search_reduction_pct",
        "time_to_best_s"
    ]].to_string())

    print("\nTotal executions:", completed)
    print("Saved:", output)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(*sys.argv[2:])))
    else:
        main()
