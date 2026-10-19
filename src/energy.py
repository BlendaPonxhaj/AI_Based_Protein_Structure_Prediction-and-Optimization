from src.protein import Protein
from src.validation import is_valid


def energy(protein: Protein) -> int:
    if not is_valid(protein):
        raise ValueError("Invalid protein conformation")

    coords = protein.coords
    seq = protein.sequence

    occupied = {
        xy: i for i, xy in enumerate(coords)
    }

    pairs = 0

    for i, (x, y) in enumerate(coords):
        if seq[i] != "H":
            continue

        neighbors = (
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1)
        )

        for xy in neighbors:
            j = occupied.get(xy)

            if (
                j is not None
                and j > i + 1
                and seq[j] == "H"
            ):
                pairs += 1

    return -pairs