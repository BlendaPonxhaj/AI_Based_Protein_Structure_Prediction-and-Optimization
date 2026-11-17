
"""Python adapter for the compiled C++ Beam+B&B engine."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

from src.protein import Protein
from src.validation import is_valid
from src.energy import energy


SRC_DIR = Path(__file__).resolve().parents[1]

EXE = SRC_DIR / "native" / (
    "beam_hp.exe" if sys.platform == "win32" else "beam_hp"
)


@dataclass(frozen=True)
class CppResult:
    protein: Protein
    energy: int
    upper_bound_contacts: int
    seconds: float
    completed_restarts: int
    complete_structures: int
    warm_start_used: bool
    expanded: int
    generated: int
    valid: int
    invalid_overlaps: int
    symmetry_pruned: int
    trapped_pruned: int
    bound_pruned: int
    beam_pruned: int

    @property
    def reached_upper_bound(self):
        return (
            -self.energy == self.upper_bound_contacts
        )


def run(
    sequence: str,
    seed=0,
    beam_width=300,
    restarts=1000,
    time_budget_s=2.0
):
    if not sequence or set(sequence) - {"H", "P"}:
        raise ValueError(
            "Sequence must contain only H and P"
        )

    if (
        beam_width < 1
        or restarts < 1
        or time_budget_s <= 0
        or seed < 0
    ):
        raise ValueError("Invalid search parameters")

    if not EXE.is_file():
        raise FileNotFoundError(
            f"Missing C++ executable: {EXE}"
        )

    command = [
        str(EXE),
        sequence,
        str(int(seed)),
        str(int(beam_width)),
        str(float(time_budget_s)),
        str(int(restarts))
    ]

    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=max(10.0, time_budget_s + 5.0),
        check=True
    )

    lines = proc.stdout.strip().splitlines()

    if (
        len(lines) != 2
        or not lines[0].startswith("RESULT ")
        or not lines[1].startswith("COORDS")
    ):
        raise RuntimeError(
            f"Malformed C++ output: {proc.stdout!r}"
        )

    fields = lines[0].split()[1:]

    if len(fields) != 14:
        raise RuntimeError(
            f"Expected 14 statistics, got {len(fields)}"
        )

    energy_value = int(fields[0])
    bound = int(fields[1])
    seconds = float(fields[2])

    counters = list(map(int, fields[3:]))

    coords = tuple(
        tuple(map(int, point.split(",")))
        for point in lines[1].split()[1:]
    )

    protein = Protein(sequence, coords)

    if (
        not is_valid(protein)
        or energy(protein) != energy_value
    ):
        raise AssertionError(
            "C++ returned invalid structure or energy"
        )

    if -energy_value > bound:
        raise AssertionError(
            "Upper bound violated"
        )

    result = CppResult(
        protein,
        energy_value,
        bound,
        seconds,
        counters[0],
        counters[1],
        bool(counters[2]),
        *counters[3:]
    )

    if (
        result.generated
        != result.valid + result.invalid_overlaps
    ):
        raise AssertionError(
            "Inconsistent candidate counts"
        )

    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()

    p.add_argument("--sequence", required=True)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=300)

    args = p.parse_args()

    r = run(
        args.sequence.upper(),
        seed=args.seed,
        time_budget_s=args.seconds,
        beam_width=args.width
    )

    print(
        "Energy:", r.energy,
        "Contacts:", -r.energy,
        "/", r.upper_bound_contacts
    )

    print("Valid:", is_valid(r.protein))
    print("Seconds:", round(r.seconds, 4))
    print("Generated:", r.generated)
    print("B&B pruned:", r.bound_pruned)
    print("Coordinates:", r.protein.coords)
