from dataclasses import dataclass
from typing import Tuple

Point = Tuple[int, int]


@dataclass(frozen=True)
class Protein:
    sequence: str
    coords: Tuple[Point, ...]

    def __post_init__(self):
        if not self.sequence or set(self.sequence) - {"H", "P"}:
            raise ValueError(
                "Sequence must be nonempty and contain only H/P"
            )

        if len(self.sequence) != len(self.coords):
            raise ValueError(
                "Sequence and coordinate lengths must match"
            )

    @property
    def length(self) -> int:
        return len(self.sequence)


def is_valid(protein: Protein) -> bool:
    coords = protein.coords

    return (
        len(set(coords)) == len(coords)
        and all(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
            for a, b in zip(coords, coords[1:])
        )
    )


def to_hp(sequence, mode="hp"):
    sequence = "".join(sequence.split()).upper()

    if not 3 <= len(sequence) <= 200:
        raise ValueError("Sequence length must be between 3 and 200.")

    if mode == "hp":
        if set(sequence) - {"H", "P"}:
            raise ValueError("Expected only H and P.")
        return sequence

    if mode == "amino":
        if set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
            raise ValueError("Invalid amino acid sequence.")

        return "".join(
            "H" if aa in "ACFILMVWY" else "P"
            for aa in sequence
        )

    raise ValueError("Invalid input mode.")
