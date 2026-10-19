import random

from src.protein import Protein
from src.validation import is_valid


STEPS = (
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1)
)


def random_protein(
    sequence: str,
    rng: random.Random,
    retries: int = 250
) -> Protein:

    for _ in range(retries):
        coords = [(0, 0)]
        occupied = {(0, 0)}

        for _ in sequence[1:]:
            x, y = coords[-1]

            choices = [
                (x + dx, y + dy)
                for dx, dy in STEPS
                if (x + dx, y + dy) not in occupied
            ]

            if not choices:
                break

            pos = rng.choice(choices)
            coords.append(pos)
            occupied.add(pos)

        if len(coords) == len(sequence):
            return Protein(sequence, tuple(coords))

    raise RuntimeError(
        "Cannot construct valid random protein"
    )


def pivot(
    protein: Protein,
    rng: random.Random,
    attempts: int = 40
) -> Protein:

    n = protein.length

    if n < 3:
        return protein

    for _ in range(attempts):
        k = rng.randrange(1, n - 1)

        px, py = protein.coords[k]
        rotation = rng.choice((1, 2, 3))

        new = list(protein.coords[:k + 1])

        for x, y in protein.coords[k + 1:]:
            dx, dy = x - px, y - py

            if rotation == 1:
                ox, oy = -dy, dx

            elif rotation == 2:
                ox, oy = -dx, -dy

            else:
                ox, oy = dy, -dx

            new.append((px + ox, py + oy))

        candidate = Protein(
            protein.sequence,
            tuple(new)
        )

        if (
            is_valid(candidate)
            and candidate.coords != protein.coords
        ):
            return candidate

    return protein


def crossover(
    a: Protein,
    b: Protein,
    rng: random.Random
) -> Protein:

    if a.sequence != b.sequence:
        raise ValueError(
            "Parents must have identical sequences"
        )

    n = a.length

    if n < 3:
        return a

    cut = rng.randrange(2, n)

    coords = list(a.coords[:cut])
    occupied = set(coords)

    for j in range(cut, n):
        x, y = coords[-1]

        bx, by = b.coords[j]
        prevx, prevy = b.coords[j - 1]

        preferred = (
            bx - prevx,
            by - prevy
        )

        directions = [
            preferred
        ] + [
            d for d in STEPS
            if d != preferred
        ]

        tail = directions[1:]
        rng.shuffle(tail)

        for dx, dy in [directions[0]] + tail:
            nxt = (x + dx, y + dy)

            if nxt not in occupied:
                coords.append(nxt)
                occupied.add(nxt)
                break

        else:
            return a

    return Protein(a.sequence, tuple(coords))

def corner_flip(
    protein: Protein,
    rng: random.Random,
    attempts: int = 40
) -> Protein:

    n = protein.length

    if n < 3:
        return protein

    for _ in range(attempts):
        i = rng.randrange(1, n - 1)

        previous = protein.coords[i - 1]
        current = protein.coords[i]
        following = protein.coords[i + 1]

        new_position = (
            previous[0] + following[0] - current[0],
            previous[1] + following[1] - current[1]
        )

        if new_position == current:
            continue

        new_coords = list(protein.coords)
        new_coords[i] = new_position

        candidate = Protein(
            protein.sequence,
            tuple(new_coords)
        )

        if is_valid(candidate):
            return candidate

    return protein

def end_move(
    protein: Protein,
    rng: random.Random,
    attempts: int = 20
) -> Protein:

    if protein.length < 2:
        return protein

    for _ in range(attempts):
        index = rng.choice(
            [0, protein.length - 1]
        )

        neighbor_index = (
            1 if index == 0
            else protein.length - 2
        )

        x, y = protein.coords[neighbor_index]

        options = [
            (x + dx, y + dy)
            for dx, dy in STEPS
        ]

        rng.shuffle(options)

        for position in options:
            if position == protein.coords[index]:
                continue

            new_coords = list(protein.coords)
            new_coords[index] = position

            candidate = Protein(
                protein.sequence,
                tuple(new_coords)
            )

            if is_valid(candidate):
                return candidate

    return protein     