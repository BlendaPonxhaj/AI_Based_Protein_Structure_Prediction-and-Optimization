import csv
import subprocess
import time

from pathlib import Path
from statistics import mean

import psutil

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


ROOT = Path("src/native").resolve()

BINARIES = {
    "Certified": ROOT / "hp_certified.exe",
    "Anchored": ROOT / "hp_anchor.exe"
}

SECONDS = 2.0

SOURCE = Path(
    "results/optimized/final_validation/detailed.csv"
)

OUTPUT = Path(
    "results/optimized/ultimate_validation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


def solve(method, seq, seed):

    start = time.perf_counter()

    p = subprocess.Popen(
        [
            str(BINARIES[method]),
            seq,
            str(seed),
            "300",
            str(SECONDS * 0.95),
            "1000"
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    peak = None

    try:
        process = psutil.Process(p.pid)
    except psutil.Error:
        process = None

    while p.poll() is None:

        if process is not None:
            try:
                memory = process.memory_info()

                rss = (
                    getattr(memory, "peak_wset", None)
                    or memory.rss
                )

                peak = max(peak or 0, rss)

            except psutil.Error:
                pass

        if time.perf_counter() - start > SECONDS + 3:
            p.kill()
            p.communicate()
            raise TimeoutError("Solver timeout")

        time.sleep(0.005)

    stdout, stderr = p.communicate()

    wall = time.perf_counter() - start

    if p.returncode != 0:
        raise RuntimeError(stderr)

    lines = stdout.strip().splitlines()

    fields = lines[0].split()

    assert fields[0] == "RESULT"

    contacts = -int(fields[1])
    upper = int(fields[2])
    native = float(fields[3])

    coords = tuple(
        tuple(map(int, point.split(",")))
        for point in lines[1].split()[1:]
    )

    protein = Protein(seq, coords)

    assert len(coords) == len(seq)
    assert is_valid(protein)
    assert energy(protein) == -contacts
    assert upper == contact_upper_bound(seq)

    # Independent validation.

    assert len(set(coords)) == len(seq)

    assert all(
        abs(x1 - x2) + abs(y1 - y2) == 1
        for (x1, y1), (x2, y2)
        in zip(coords, coords[1:])
    )

    independent_contacts = sum(
        seq[i] == seq[j] == "H"
        and (
            abs(coords[i][0] - coords[j][0])
            + abs(coords[i][1] - coords[j][1])
        ) == 1
        for i in range(len(seq))
        for j in range(i + 2, len(seq))
    )

    assert independent_contacts == contacts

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

    return {
        "contacts": contacts,
        "energy": -contacts,
        "upper_bound": upper,
        "certified_upper": certified_upper,
        "status": status,
        "gap": upper - contacts,
        "certified_gap": certified_upper - contacts,
        "upper_ratio": (
            100 * contacts / upper
            if upper else 100.0
        ),
        "wall": wall,
        "native": native,
        "peak_ram_mib": (
            peak / (1024 * 1024)
            if peak else None
        ),
        "overrun": int(wall > SECONDS),
        "valid": 1
    }


with SOURCE.open(encoding="utf-8") as f:

    previous = [
        row for row in csv.DictReader(f)
        if row["algorithm"] == "AHPFO"
    ]


cases = {}

for row in previous:

    key = (
        row["dataset"],
        row["case"]
    )

    cases.setdefault(key, []).append(row)


rows = []
comparisons = []

print(
    "DATASET      CASE      UB   "
    "CERTIFIED   ANCHORED   GAIN"
)

for i, ((dataset, case), group) in enumerate(cases.items()):

    scores = {
        "Certified": [],
        "Anchored": []
    }

    for j, row in enumerate(group):

        seq = row["sequence"]
        seed = int(row["seed"])

        reference = (
            int(row["reference"])
            if row["reference"] else None
        )

        order = ["Certified", "Anchored"]

        if (i + j) % 2:
            order.reverse()

        pair = {}

        for method in order:

            result = solve(method, seq, seed)

            pair[method] = result

            contacts = result["contacts"]
            upper = result["upper_bound"]

            scores[method].append(contacts)

            if reference is not None:
                assert reference <= result["certified_upper"]

            rows.append({
                "dataset": dataset,
                "case": case,
                "sequence": seq,
                "length": len(seq),
                "seed": seed,
                "algorithm": method,
                **result,
                "reference": reference,
                "reference_ratio": (
                    100 * contacts / reference
                    if reference else None
                )
            })

        assert (
            pair["Anchored"]["contacts"]
            <= pair["Certified"]["certified_upper"]
        )

        assert (
            pair["Certified"]["contacts"]
            <= pair["Anchored"]["certified_upper"]
        )

    old = mean(scores["Certified"])
    new = mean(scores["Anchored"])

    gain = new - old

    comparisons.append({
        "dataset": dataset,
        "case": case,
        "gain": gain
    })

    print(
        f"{dataset:12} "
        f"{case:8} "
        f"{upper:3} "
        f"{old:11.2f} "
        f"{new:10.2f} "
        f"{gain:+7.2f}",
        flush=True
    )

    with (OUTPUT / "detailed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


for dataset in ("Literature", "Holdout", "ALL"):

    print(f"\n{dataset.upper()} RESULTS")

    for method in BINARIES:

        group = [
            r for r in rows
            if r["algorithm"] == method
            and (
                dataset == "ALL"
                or r["dataset"] == dataset
            )
        ]

        ram = [
            r["peak_ram_mib"] for r in group
            if r["peak_ram_mib"] is not None
        ]

        print("\nAlgorithm:", method)
        print("Runs:", len(group))

        print(
            "Upper ratio:",
            f"{mean(r['upper_ratio'] for r in group):.2f}%"
        )

        print(
            "Mean gap:",
            f"{mean(r['gap'] for r in group):.2f}"
        )

        print(
            "Mean certified gap:",
            f"{mean(r['certified_gap'] for r in group):.2f}"
        )

        print(
            "Mean wall:",
            f"{mean(r['wall'] for r in group):.4f}s"
        )

        print(
            "Max wall:",
            f"{max(r['wall'] for r in group):.4f}s"
        )

        print(
            "Mean peak RAM:",
            f"{mean(ram):.2f} MiB" if ram else "N/A"
        )

        print(
            "Max peak RAM:",
            f"{max(ram):.2f} MiB" if ram else "N/A"
        )

        print("RAM samples:", len(ram), "/", len(group))

        print(
            "Proven optimal:",
            sum(r["status"] == "OPTIMAL" for r in group),
            "/", len(group)
        )

        print(
            "Valid:",
            sum(r["valid"] for r in group),
            "/", len(group)
        )

        print(
            "Overruns:",
            sum(r["overrun"] for r in group),
            "/", len(group)
        )

        if dataset == "Literature":

            print(
                "Reference ratio:",
                f"{mean(r['reference_ratio'] for r in group):.2f}%"
            )

            print(
                "Reference hits:",
                sum(
                    r["contacts"] >= r["reference"]
                    for r in group
                ),
                "/", len(group)
            )

    gains = [
        r["gain"] for r in comparisons
        if dataset == "ALL"
        or r["dataset"] == dataset
    ]

    print(
        "\nAnchored vs Certified:",
        sum(g > 0 for g in gains), "wins /",
        sum(g == 0 for g in gains), "ties /",
        sum(g < 0 for g in gains), "losses"
    )

print("\nSaved:", OUTPUT / "detailed.csv")