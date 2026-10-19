
import random

from src.protein import Protein
from src.energy import energy
from src.moves import pivot, corner_flip, end_move


def improve(
    start: Protein,
    rng: random.Random,
    steps: int = 100
) -> tuple[Protein, int]:

    if steps < 0:
        raise ValueError("steps must be non-negative")

    current = start
    current_e = energy(current)

    best = current
    best_e = current_e

    evaluations = 1

    operators = [
        pivot,
        corner_flip,
        end_move
    ]

    for _ in range(steps):

        operator = rng.choice(operators)

        candidate = operator(
            current,
            rng
        )

        if candidate.coords == current.coords:
            continue

        candidate_e = energy(candidate)
        evaluations += 1

        # Accept improvements and neutral moves
        if candidate_e <= current_e:
            current = candidate
            current_e = candidate_e

        # Preserve the best solution found
        if current_e < best_e:
            best = current
            best_e = current_e

    return best, evaluations
