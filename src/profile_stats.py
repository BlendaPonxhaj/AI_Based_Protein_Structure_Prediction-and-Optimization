
import subprocess
import csv

from pathlib import Path

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid


BINARY = (
    Path(__file__).resolve().parent
    / "native"
    / "hp_profiled.exe"
)


def percentage(numerator, denominator):

    return (
        100 * numerator / denominator
        if denominator else 0.0
    )


def parse_stats(stdout):

    lines = stdout.strip().splitlines()

    result = next(
        line.split()
        for line in lines
        if line.startswith("RESULT ")
    )

    sparse = dict(zip(
        (
            "restarts",
            "complete_legacy",
            "warm_start",
            "expanded",
            "generated",
            "valid",
            "overlap",
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned"
        ),
        map(int, result[4:])
    ))

    profiles = {}

    convergence = []

    remc = {
        "attempts": 0,
        "valid_moves": 0,
        "accepted_moves": 0,
        "exchanges": 0
    }

    for line in lines:

        fields = line.split()

        if not fields:
            continue

        if fields[0] == "PROFILE":

            profiles[fields[1]] = list(
                map(int, fields[2:])
            )

        elif fields[0] == "TRACE":

            convergence.append({
                "seconds": float(fields[1]),
                "contacts": int(fields[2]),
                "energy": -int(fields[2]),
                "phase": fields[3]
            })

        elif fields[0] == "REMC":

            remc = dict(zip(
                remc.keys(),
                map(int, fields[1:])
            ))

    anchor = dict(zip(
        (
            "expanded",
            "generated",
            "valid",
            "overlap",
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned",
            "closure",
            "domain",
            "complete"
        ),
        profiles["ANCHOR"]
    ))

    exact = dict(zip(
        (
            "nodes",
            "generated",
            "valid",
            "overlap",
            "symmetry",
            "trapped",
            "bounded",
            "complete"
        ),
        profiles["EXACT"]
    ))

    sparse["complete"] = (
        profiles["SPARSE_COMPLETE"][0]
    )

    remc["unavailable"] = (
        profiles["REMC_REJECTS"][0]
    )

    remc["invalid_moves"] = (
        profiles["REMC_REJECTS"][1]
    )

    # Check consistency of counters.

    for group in (sparse, anchor, exact):

        assert group["generated"] == (
            group["valid"] + group["overlap"]
        )

    assert remc["attempts"] == (
        remc["valid_moves"]
        + remc["unavailable"]
        + remc["invalid_moves"]
    )

    assert (
        remc["accepted_moves"]
        <= remc["valid_moves"]
    )

    contacts = -int(result[1])

    # Verify real convergence history.

    assert convergence

    assert convergence[0]["contacts"] == 0

    assert convergence[-1]["contacts"] == contacts

    for a, b in zip(
        convergence,
        convergence[1:]
    ):

        assert a["seconds"] <= b["seconds"]

        assert a["contacts"] <= b["contacts"]

    sparse["pruned"] = sum(
        sparse[k]
        for k in (
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned"
        )
    )

    anchor["pruned"] = sum(
        anchor[k]
        for k in (
            "symmetry",
            "trapped",
            "bounded",
            "beam_pruned",
            "closure",
            "domain"
        )
    )

    assert sparse["pruned"] <= sparse["valid"]
    assert anchor["pruned"] <= anchor["valid"]

    sparse["pruning_pct"] = percentage(
        sparse["pruned"],
        sparse["valid"]
    )

    anchor["pruning_pct"] = percentage(
        anchor["pruned"],
        anchor["valid"]
    )

    exact["bound_pruning_pct"] = percentage(
        exact["bounded"],
        exact["nodes"]
    )

    remc["acceptance_pct"] = percentage(
        remc["accepted_moves"],
        remc["valid_moves"]
    )

    return {
        "contacts": contacts,
        "sparse": sparse,
        "anchor": anchor,
        "exact": exact,
        "remc": remc,
        "convergence": convergence
    }


def test(name, sequence):

    process = subprocess.run(
        [
            str(BINARY),
            sequence,
            "5002",
            "300",
            "1.9",
            "1000"
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5
    )

    stats = parse_stats(process.stdout)

    coords = next(
        line.split()[1:]
        for line in process.stdout.splitlines()
        if line.startswith("COORDS ")
    )

    protein = Protein(
        sequence,
        tuple(
            tuple(map(int, p.split(",")))
            for p in coords
        )
    )

    assert is_valid(protein)
    assert energy(protein) == -stats["contacts"]

    print("\n" + "=" * 60)
    print("CASE:", name)
    print("Length:", len(sequence))
    print("Contacts:", stats["contacts"])
    print("Valid structure:", True)

    for phase in (
        "sparse",
        "anchor",
        "exact",
        "remc"
    ):

        print("\n" + phase.upper())

        for key, value in stats[phase].items():

            if isinstance(value, float):
                print(f"{key}: {value:.2f}%")
            else:
                print(f"{key}: {value}")

    print("\nCONVERGENCE")

    for point in stats["convergence"]:

        print(
            f"{point['seconds']:.6f}s",
            f"contacts={point['contacts']}",
            f"energy={point['energy']}",
            point["phase"]
        )

    output = Path("results/optimized/profiling")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    path = output / f"{name}_convergence.csv"

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seconds",
                "contacts",
                "energy",
                "phase"
            ]
        )

        writer.writeheader()
        writer.writerows(
            stats["convergence"]
        )

    print("\nSaved:", path)


if __name__ == "__main__":

    test("HHHH", "HHHH")

    test(
        "N20",
        "PPHHHHHHHPHPPHPHHPHP"
    )

    test(
        "S1-8",
        "HHHHHHHHHHHHPHPHPPHHPPHHPPHPPHHPP"
        "HHPPHPPHHPPHHPPHPHPHHHHHHHHHHHH"
    )
