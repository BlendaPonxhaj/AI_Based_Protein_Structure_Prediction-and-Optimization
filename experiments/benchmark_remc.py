
import argparse
import re
import subprocess
import tempfile

from pathlib import Path
from statistics import mean

from src.algorithms import ahpfo
from experiments.benchmark_mw_final import (
    generate_cases,
    write_csv
)


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "src/native/hp_profiled.cpp"

METHODS = (
    "WITH_REMC",
    "WITHOUT_REMC"
)


def build_cases(full=False):

    return [
        (cohort, name, sequence, reference)

        for cohort, name, sequence, reference
        in generate_cases()

        if len(sequence) > 30

        and (
            full
            or cohort == "Literature"
            or (
                len(sequence) in (40, 60, 100, 200)
                and name.endswith(("_H30", "_H70"))
            )
        )
    ]


def disable_remc(source):

    start = source.index("int run_long(")
    end = source.index("int solver_main(", start)

    section = source[start:end]

    section, matches = re.subn(
        r"\bmc\.run\s*\("
        r"\s*beam\s*,\s*budget\s*\)\s*;",

        "beam.deadline_s = budget;\n"
        "        beam.run(width, restarts, false, seed);",

        section
    )

    if matches != 1:
        raise RuntimeError(
            "Expected exactly one hybrid REMC call."
        )

    return (
        source[:start]
        + section
        + source[end:]
    )


def compile_engine(source, folder, name):

    cpp = folder / f"{name}.cpp"
    exe = folder / f"{name}.exe"

    cpp.write_text(
        source,
        encoding="utf-8"
    )

    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            str(cpp),
            "-o",
            str(exe)
        ],
        check=True
    )

    return exe


def average_ram(rows):

    values = [
        r["peak_ram_mib"]
        for r in rows
        if r["peak_ram_mib"] is not None
    ]

    return mean(values) if values else None


def summarize(rows):

    summaries = []

    for name in dict.fromkeys(
        r["case"] for r in rows
    ):

        a = {
            r["seed"]: r
            for r in rows
            if r["case"] == name
            and r["method"] == "WITH_REMC"
        }

        b = {
            r["seed"]: r
            for r in rows
            if r["case"] == name
            and r["method"] == "WITHOUT_REMC"
        }

        differences = [
            a[s]["contacts"] - b[s]["contacts"]
            for s in a
        ]

        av = list(a.values())
        bv = list(b.values())

        summaries.append({

            "case": name,

            "length": av[0]["length"],

            "with_remc": mean(
                r["contacts"] for r in av
            ),

            "without_remc": mean(
                r["contacts"] for r in bv
            ),

            "mean_gain": mean(differences),

            "wins": sum(
                d > 0 for d in differences
            ),

            "ties": sum(
                d == 0 for d in differences
            ),

            "losses": sum(
                d < 0 for d in differences
            ),

            "remc_activated": sum(
                r["remc_attempts"] > 0
                for r in av
            ),

            "runtime_with": mean(
                r["runtime"] for r in av
            ),

            "runtime_without": mean(
                r["runtime"] for r in bv
            ),

            "ram_with": average_ram(av),

            "ram_without": average_ram(bv),

            "optimal_with": sum(
                r["optimal"] for r in av
            ),

            "optimal_without": sum(
                r["optimal"] for r in bv
            )
        })

    return summaries


def benchmark(seconds, repeats, width, full):

    source = SOURCE.read_text(
        encoding="utf-8-sig"
    )

    if "int comparison_main(" not in source:
        raise RuntimeError(
            "Expected the merged native engine."
        )

    disabled = disable_remc(source)

    output = (
        ROOT
        / "results/optimized/remc_ablation"
        / (
            f"{seconds:g}s_{repeats}seeds_w{width}_"
            f"{'all' if full else 'selected'}"
        )
    )

    cases = build_cases(full)

    print("Cases:", len(cases))
    print("Runs:", len(cases) * repeats * 2)

    rows = []

    original_binary = ahpfo.BINARY

    with tempfile.TemporaryDirectory() as tmp:

        folder = Path(tmp)

        binaries = {

            "WITH_REMC": compile_engine(
                source,
                folder,
                "with_remc"
            ),

            "WITHOUT_REMC": compile_engine(
                disabled,
                folder,
                "without_remc"
            )
        }

        try:

            for cohort, name, sequence, reference in cases:

                for seed in range(1, repeats + 1):

                    methods = (
                        METHODS
                        if seed % 2
                        else METHODS[::-1]
                    )

                    for method in methods:

                        ahpfo.BINARY = binaries[method]

                        result = ahpfo.run(
                            sequence=sequence,
                            algorithm="AHPFO_MW_CORE",
                            seed=seed,
                            seconds=seconds,
                            beam_width=width
                        )

                        attempts = (
                            result.remc_stats["attempts"]
                        )

                        if (
                            method == "WITHOUT_REMC"
                            and attempts != 0
                        ):
                            raise RuntimeError(
                                "REMC is still active."
                            )

                        rows.append({

                            "cohort": cohort,
                            "case": name,
                            "sequence": sequence,
                            "length": len(sequence),
                            "reference": reference,
                            "seed": seed,
                            "method": method,

                            "contacts": result.contacts,
                            "energy": result.energy,

                            "certified_upper":
                                result.certified_upper,

                            "optimal": int(result.optimal),

                            "runtime":
                                result.wall_seconds,

                            "native_seconds":
                                result.native_seconds,

                            "peak_ram_mib":
                                result.peak_ram_mib,

                            "time_to_best":
                                result.time_to_best,

                            "beam_generated":
                                result.beam_stats["generated"],

                            "anchor_generated":
                                result.anchor_stats["generated"],

                            "remc_attempts":
                                attempts,

                            "remc_accepted":
                                result.remc_stats["accepted_moves"]
                        })

                        print(
                            name,
                            seed,
                            method,
                            "contacts =", result.contacts,
                            "REMC =", attempts,
                            flush=True
                        )

                    write_csv(
                        output / "detailed.csv",
                        rows
                    )

        finally:

            ahpfo.BINARY = original_binary

    summary = summarize(rows)

    write_csv(
        output / "summary.csv",
        summary
    )

    print("\nFINAL RESULTS\n")

    for row in summary:

        print(
            row["case"],
            "| With:", round(row["with_remc"], 2),
            "| Without:", round(row["without_remc"], 2),
            "| Gain:", round(row["mean_gain"], 2),
            "| W/T/L:",
            f'{row["wins"]}/{row["ties"]}/{row["losses"]}',
            "| Activated:", row["remc_activated"]
        )

    print("\nTotal wins:",
          sum(r["wins"] for r in summary))

    print("Total ties:",
          sum(r["ties"] for r in summary))

    print("Total losses:",
          sum(r["losses"] for r in summary))

    print("Mean contact gain:",
          round(mean(
              r["mean_gain"] for r in summary
          ), 4))

    print("\nSaved:", output)


if __name__ == "__main__":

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
        "--full",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        not 0 < args.seconds <= 600
        or args.repeats < 1
        or not 1 <= args.width <= 20000
    ):
        parser.error("Invalid benchmark arguments")

    benchmark(
        args.seconds,
        args.repeats,
        args.width,
        args.full
    )
