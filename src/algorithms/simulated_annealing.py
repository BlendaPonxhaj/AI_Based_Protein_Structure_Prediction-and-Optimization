import math
import random

from src.protein import Protein
from src.energy import energy
from src.moves import random_protein, pivot


def run(
    sequence: str,
    seed: int = 0,
    steps: int = 3200,
    initial_temp: float = 3.0,
    cooling: float = 0.998
) -> tuple[Protein, list[int], int]:

    if initial_temp <= 0 or not 0 < cooling < 1:
        raise ValueError("Invalid annealing temperature/schedule")
    if steps < 0:
        raise ValueError("steps must be non-negative")

    rng = random.Random(seed)
    current = random_protein(sequence, rng)
    current_e = energy(current)
    best = current
    best_e = current_e
    history = [best_e]
    evaluations = 1

    for i in range(steps):
        candidate = pivot(current, rng)

        if candidate.coords == current.coords:
            history.append(best_e)
            continue

        e = energy(candidate)
        evaluations += 1
        temperature = max(1e-6, initial_temp * (cooling ** i))

        if e <= current_e or rng.random() < math.exp((current_e - e) / temperature):
            current = candidate
            current_e = e

        if current_e < best_e:
            best = current
            best_e = current_e

        history.append(best_e)

    return best, history, evaluations
