
import math
import subprocess
import threading
import time

from dataclasses import dataclass
from pathlib import Path

import psutil

from src.protein import Protein, is_valid
from src.energy import energy
from src.minwalk_bound import contact_upper_bound


BINARY = (
    Path(__file__).resolve().parents[1]
    / "native"
    / "hp_solver.exe"
)

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = frozenset("ACFILMVWY")

METHODS = ("AHPFO", "BEAM", "EXACT", "REMC", "AHPFO_MW_BOUND", "AHPFO_MW_EXPOSED", "AHPFO_MW_CORE")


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


def normalize(sequence):
    return "".join(sequence.split()).upper()


def to_hp(sequence, mode="hp"):

    sequence = normalize(sequence)

    if not 3 <= len(sequence) <= 200:
        raise ValueError(
            "Sequence length must be between 3 and 200."
        )

    if mode == "hp":

        if set(sequence) - {"H", "P"}:
            raise ValueError(
                "HP sequences must contain only H and P."
            )

        return sequence

    if mode == "amino":

        invalid = set(sequence) - AMINO_ACIDS

        if invalid:
            raise ValueError(
                "Invalid amino acids: "
                + ", ".join(sorted(invalid))
            )

        return "".join(
            "H" if aa in HYDROPHOBIC else "P"
            for aa in sequence
        )

    raise ValueError("Invalid input mode.")


@dataclass(frozen=True)
class AHPFOResult:

    protein: Protein
    input_sequence: str
    input_mode: str
    interaction_strength: float
    algorithm: str

    energy: float
    contacts: int
    upper_bound: int
    certified_upper: int
    status: str

    wall_seconds: float
    native_seconds: float
    peak_ram_mib: float | None

    beam_stats: dict
    anchor_stats: dict
    exact_stats: dict
    remc_stats: dict
    convergence: list

    @property
    def gap(self):
        return self.upper_bound - self.contacts

    @property
    def certified_gap(self):
        return self.certified_upper - self.contacts

    @property
    def ratio(self):
        return (
            100 * self.contacts / self.upper_bound
            if self.upper_bound else 100.0
        )

    @property
    def optimal(self):
        return self.status == "OPTIMAL"

    @property
    def exact_nodes(self):
        return self.exact_stats["nodes"]

    @property
    def time_to_best(self):
        return next(
            p["seconds"]
            for p in self.convergence
            if p["contacts"] == self.contacts
        )


def run(
    sequence: str,
    seed: int = 123,
    beam_width: int = 300,
    seconds: float = 2.0,
    input_mode: str = "hp",
    interaction_strength: float = 1.0,
    algorithm: str = "AHPFO"
) -> AHPFOResult:

    original = normalize(sequence)
    hp = to_hp(original, input_mode)

    if algorithm not in METHODS:
        raise ValueError("Invalid algorithm.")

    if (
        not math.isfinite(interaction_strength)
        or interaction_strength <= 0
    ):
        raise ValueError(
            "Interaction strength must be positive."
        )

    if not 0 < seconds <= 600:
        raise ValueError("Invalid time budget.")

    if not 1 <= beam_width <= 20000:
        raise ValueError("Invalid beam width.")

    if not 0 <= seed < 2**64:
        raise ValueError("Invalid seed.")

    if not BINARY.exists():
        raise FileNotFoundError(
            "Run: python -m src.build_native"
        )

    started = time.perf_counter()

    process = subprocess.Popen(
        [
            str(BINARY),
            hp,
            str(seed),
            str(beam_width),
            str(seconds * 0.95),
            "1000",
            algorithm
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    peak_bytes = 0
    stopped = threading.Event()

    def monitor():

        nonlocal peak_bytes

        try:
            native = psutil.Process(process.pid)

            while not stopped.is_set():

                info = native.memory_info()

                peak_bytes = max(
                    peak_bytes,
                    getattr(info, "peak_wset", None)
                    or info.rss
                )

                stopped.wait(0.005)

        except psutil.Error:
            pass

    worker = threading.Thread(
        target=monitor,
        daemon=True
    )

    worker.start()

    try:

        stdout, stderr = process.communicate(
            timeout=seconds + 3
        )

    except subprocess.TimeoutExpired:

        process.kill()
        process.communicate()

        raise TimeoutError("Solver timeout.")

    finally:

        wall = time.perf_counter() - started

        stopped.set()
        worker.join()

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
    native_seconds = float(fields[3])

    coordinate_line = next(
        line.split()[1:]
        for line in lines
        if line.startswith("COORDS ")
    )

    coords = tuple(
        tuple(map(int, p.split(",")))
        for p in coordinate_line
    )

    certificate = next(
        line.split()
        for line in lines
        if line.startswith("CERTIFICATE ")
    )

    status = certificate[1]
    certified_upper = int(certificate[2])

    protein = Protein(hp, coords)

    if len(coords) != len(hp) or not is_valid(protein):
        raise RuntimeError("Invalid structure.")

    if energy(protein) != -contacts:
        raise RuntimeError("Energy mismatch.")

    if upper != contact_upper_bound(hp):
        raise RuntimeError("Upper bound mismatch.")

    if not 0 <= contacts <= certified_upper <= upper:
        raise RuntimeError("Invalid certificate.")

    if status not in ("OPTIMAL", "FEASIBLE"):
        raise RuntimeError("Invalid solver status.")

    if status == "OPTIMAL" and contacts != certified_upper:
        raise RuntimeError("Invalid optimality certificate.")

    stats = parse_stats(stdout)

    if stats["contacts"] != contacts:
        raise RuntimeError("Statistics mismatch.")

    convergence = [
        {
            **point,
            "energy": (
                -interaction_strength
                * point["contacts"]
            )
        }
        for point in stats["convergence"]
    ]

    return AHPFOResult(
        protein=protein,
        input_sequence=original,
        input_mode=input_mode,
        interaction_strength=interaction_strength,
        algorithm=algorithm,
        energy=-interaction_strength * contacts,
        contacts=contacts,
        upper_bound=upper,
        certified_upper=certified_upper,
        status=status,
        wall_seconds=wall,
        native_seconds=native_seconds,
        peak_ram_mib=(
            peak_bytes / 1024**2
            if peak_bytes else None
        ),
        beam_stats=stats["sparse"],
        anchor_stats=stats["anchor"],
        exact_stats=stats["exact"],
        remc_stats=stats["remc"],
        convergence=convergence
    )
