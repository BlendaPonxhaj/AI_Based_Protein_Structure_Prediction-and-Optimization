
import argparse
import random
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
    "WITH_ANCHOR",
    "WITHOUT_ANCHOR"
)


def build_cases():

    cases = [
        (name, sequence, reference)
        for _, name, sequence, reference
        in generate_cases()
        if name in ("S1-7", "S1-8")
    ]

    for n in (36, 48, 60):

        for density in (70, 80):

            rng = random.Random(
                2026 + n + density
            )

            h_count = round(n * density / 100)

            middle = (
                ["H"] * (h_count - 18)
                + ["P"] * (n - h_count - 6)
            )

            rng.shuffle(middle)

            terminal = list("H" * 9 + "P" * 3)

            rng.shuffle(terminal)
            left = "".join(terminal)

            rng.shuffle(terminal)
            right = "".join(terminal)

            sequence = (
                left
                + "".join(middle)
                + right
            )

            cases.append((
                f"N{n}_H{density}",
                sequence,
                None
            ))

    return cases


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


def summarize(rows):

    summaries = []

    for name in dict.fromkeys(
        r["case"] for r in rows
    ):

        subset = [
            r for r in rows
            if r["case"] == name
        ]

        with_anchor = {
            r["seed"]: r
            for r in subset
            if r["method"] == "WITH_ANCHOR"
        }

        without_anchor = {
            r["seed"]: r
            for r in subset
            if r["method"] == "WITHOUT_ANCHOR"
        }

        differences = [
            with_anchor[s]["contacts"]
            - without_anchor[s]["contacts"]
            for s in with_anchor
        ]

        a = list(with_anchor.values())
        b = list(without_anchor.values())

        summaries.append({

            "case": name,

            "with_anchor": mean(
                r["contacts"] for r in a
            ),

            "without_anchor": mean(
                r["contacts"] for r in b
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

            "anchor_activated": sum(
                r["anchor_generated"] > 0
                for r in a
            ),

            "runtime_with": mean(
                r["runtime"] for r in a
            ),

            "runtime_without": mean(
                r["runtime"] for r in b
            ),

            "optimal_with": sum(
                r["optimal"] for r in a
            ),

            "optimal_without": sum(
                r["optimal"] for r in b
            )
        })

    return summaries


def benchmark(seconds, repeats, width):

    source = SOURCE.read_text(
        encoding="utf-8-sig"
    )

    if "int comparison_main(" not in source:
        raise RuntimeError(
            "Native engine has not been merged."
        )

    disabled, matches = re.subn(
        r"(?m)^[ \t]*run_anchored\s*"
        r"\(\s*beam\s*,\s*width\s*,"
        r"\s*budget\s*\*\s*0\.40\s*\)\s*;",
        "        // Anchored Beam disabled.",
        source
    )

    if matches != 1:
        raise RuntimeError(
            "Expected exactly one Anchored Beam call."
        )

    output = (
        ROOT
        / "results/optimized/anchor_ablation"
        / f"{seconds:g}s_{repeats}seeds_w{width}"
    )

    rows = []

    original_binary = ahpfo.BINARY

    with tempfile.TemporaryDirectory() as tmp:

        folder = Path(tmp)

        binaries = {

            "WITH_ANCHOR": compile_engine(
                source,
                folder,
                "with_anchor"
            ),

            "WITHOUT_ANCHOR": compile_engine(
                disabled,
                folder,
                "without_anchor"
            )
        }

        try:

            for name, sequence, reference in build_cases():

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

                        generated = (
                            result.anchor_stats["generated"]
                        )

                        if (
                            method == "WITHOUT_ANCHOR"
                            and generated != 0
                        ):
                            raise RuntimeError(
                                "Anchored Beam is still active."
                            )

                        rows.append({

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

                            "peak_ram_mib":
                                result.peak_ram_mib,

                            "anchor_generated":
                                generated,

                            "anchor_complete":
                                result.anchor_stats["complete"],

                            "remc_attempts":
                                result.remc_stats["attempts"]
                        })

                        print(
                            name,
                            seed,
                            method,
                            "contacts =", result.contacts,
                            "anchor =", generated,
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
            "| With:", round(row["with_anchor"], 2),
            "| Without:", round(row["without_anchor"], 2),
            "| Gain:", round(row["mean_gain"], 2),
            "| W/T/L:",
            f'{row["wins"]}/{row["ties"]}/{row["losses"]}',
            "| Activated:", row["anchor_activated"]
        )

    print("\nTotal wins:",
          sum(r["wins"] for r in summary))

    print("Total ties:",
          sum(r["ties"] for r in summary))

    print("Total losses:",
          sum(r["losses"] for r in summary))

    print("\nSaved:", output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds", type=float, default=2.0
    )

    parser.add_argument(
        "--repeats", type=int, default=10
    )

    parser.add_argument(
        "--width", type=int, default=300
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
        args.width
    )
