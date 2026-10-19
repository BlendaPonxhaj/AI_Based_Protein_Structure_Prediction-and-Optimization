from src.protein import Protein


def is_valid(protein: Protein) -> bool:
    coords = protein.coords

    return (
        len(set(coords)) == len(coords)
        and all(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
            for a, b in zip(coords, coords[1:])
        )
    )