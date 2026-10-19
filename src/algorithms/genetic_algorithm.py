import random

from src.protein import Protein
from src.energy import energy
from src.moves import random_protein, pivot, crossover
from src.algorithms.local_search import improve


def run(
    sequence: str,
    seed: int = 0,
    population_size: int = 35,
    generations: int = 90,
    mutation_rate: float = 0.7,
    local_steps: int = 0
) -> tuple[Protein, list[int], int]:

    if population_size < 2:
        raise ValueError("population_size must be >= 2")
    if generations < 0:
        raise ValueError("generations must be non-negative")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1")
    if local_steps < 0:
        raise ValueError("local_steps must be non-negative")

    rng = random.Random(seed)

    population = [
        random_protein(sequence, rng)
        for _ in range(population_size)
    ]

    scored = [(energy(p), p) for p in population]
    evaluations = len(scored)

    best_e, best = min(scored, key=lambda item: item[0])
    history = [best_e]

    for _ in range(generations):
        scored.sort(key=lambda item: item[0])
        new = [scored[0][1]]

        def tournament():
            candidates = rng.sample(scored, min(3, len(scored)))
            return min(candidates, key=lambda item: item[0])[1]

        while len(new) < population_size:
            parent1 = tournament()
            parent2 = tournament()
            child = crossover(parent1, parent2, rng)

            if rng.random() < mutation_rate:
                child = pivot(child, rng)

            new.append(child)

        scored = [(energy(p), p) for p in new]
        evaluations += len(scored)
        current_e, current = min(scored, key=lambda item: item[0])

        if current_e < best_e:
            best_e = current_e
            best = current

        history.append(best_e)

    if local_steps:
        best, extra = improve(best, rng, local_steps)
        evaluations += extra
        history.append(energy(best))

    return best, history, evaluations
