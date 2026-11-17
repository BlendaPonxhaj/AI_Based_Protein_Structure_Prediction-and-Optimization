import csv

from math import isqrt
from pathlib import Path
from statistics import mean

import src.benchmark_final as benchmark


ROOT = Path("src/native").resolve()

BINARIES = {
    "AHPFO": ROOT / "hp_final.exe",
    "Certified": ROOT / "hp_certified.exe"
}

SECONDS = 2.0

path = Path(
    "results/optimized/final_validation/detailed.csv"
)

with path.open(encoding="utf-8") as f:
    previous = list(csv.DictReader(f))


def geometric_bound(seq):

    h = seq.count("H")

    backbone = sum(
        a == b == "H"
        for a, b in zip(seq, seq[1:])
    )

    root = isqrt(4 * h)

    if root * root < 4 * h:
        root += 1

    return 2 * h - root - backbone


def solve(method, sequence, seed):

    original_binary = benchmark.BINARY

    try:

        benchmark.BINARY = BINARIES[method]

        return benchmark.solve_final(
            sequence,
            seed,
            SECONDS
        )

    finally:

        benchmark.BINARY = original_binary


cases = {}

for row in previous:

    if row["algorithm"] != "AHPFO":
        continue

    seq = row["sequence"]
    parity = int(row["upper_bound"])

    tight = min(
        parity,
        geometric_bound(seq)
    )

    if len(seq) <= 30 or tight >= parity:
        continue

    key = (
        row["dataset"],
        row["case"]
    )

    cases.setdefault(key, []).append(row)


results = []
gains = []

print("Affected cases:", len(cases))

print(
    "CASE      UB  NEW_UB  AHPFO  CERTIFIED "
    "OLD_TIME   NEW_TIME"
)

for i, ((dataset, case), group) in enumerate(cases.items()):

    old_results = []
    new_results = []

    for j, row in enumerate(group):

        seq = row["sequence"]
        seed = int(row["seed"])

        parity = int(row["upper_bound"])

        tight = min(
            parity,
            geometric_bound(seq)
        )

        order = ["AHPFO", "Certified"]

        if (i + j) % 2:
            order.reverse()

        pair = {}

        for method in order:

            result = solve(
                method,
                seq,
                seed
            )

            pair[method] = result

            results.append({
                "dataset": dataset,
                "case": case,
                "sequence": seq,
                "seed": seed,
                "algorithm": method,
                "geometric_bound": tight,
                **result
            })

        old = pair["AHPFO"]
        new = pair["Certified"]

        assert old["upper_bound"] == parity
        assert new["upper_bound"] == parity

        assert new["certified_upper"] == tight

        assert old["contacts"] <= tight
        assert new["contacts"] <= tight

        if row["reference"]:
            assert int(row["reference"]) <= tight

        old_results.append(old)
        new_results.append(new)

    old_mean = mean(
        r["contacts"] for r in old_results
    )

    new_mean = mean(
        r["contacts"] for r in new_results
    )

    gains.append(new_mean - old_mean)

    old_time = mean(
        r["wall_seconds"] for r in old_results
    )

    new_time = mean(
        r["wall_seconds"] for r in new_results
    )

    print(
        f"{case:8} "
        f"{parity:3} "
        f"{tight:7} "
        f"{old_mean:6.2f} "
        f"{new_mean:10.2f} "
        f"{old_time:8.4f}s "
        f"{new_time:8.4f}s",
        flush=True
    )


if results:

    print("\nOVERALL RESULTS")

    for method in BINARIES:

        group = [
            r for r in results
            if r["algorithm"] == method
        ]

        print("\nAlgorithm:", method)

        print(
            "Mean wall:",
            f"{mean(r['wall_seconds'] for r in group):.4f}s"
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
            sum(
                r["overrun"]
                for r in group
            )
        )

    print(
        "\nCertified vs AHPFO:",
        sum(g > 0 for g in gains), "wins /",
        sum(g == 0 for g in gains), "ties /",
        sum(g < 0 for g in gains), "losses"
    )

    output = Path(
        "results/optimized/certified_comparison"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    with (output / "detailed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nSaved:", output / "detailed.csv")