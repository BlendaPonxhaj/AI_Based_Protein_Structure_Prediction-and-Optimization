
import math
import random
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from src.energy import energy
from src.moves import (
    random_protein,
    pivot,
    corner_flip,
    end_move
)
from src.ml.features import extract


@lru_cache(maxsize=2)
def load_model(model_path):
    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(
            "Train the ML model first."
        )

    # Load only trusted model files
    model = joblib.load(path)
    model.n_jobs = 1

    return model


def run(
    sequence: str,
    model_path: str = "results/energy_surrogate.joblib",
    seed: int = 42,
    rounds: int = 200,
    pool_size: int = 12,
    top_k: int = 3,
    exploration_rate: float = 0.15,
    use_ml: bool = True
):
    if rounds < 0 or pool_size < 1:
        raise ValueError("Invalid search parameters")

    if not 1 <= top_k <= pool_size:
        raise ValueError("Invalid top_k")

    if not 0 <= exploration_rate <= 1:
        raise ValueError("Invalid exploration rate")

    model = None

    if use_ml:
        model = load_model(
            str(Path(model_path).resolve())
        )

    rng = random.Random(seed)

    current = random_protein(sequence, rng)
    current_energy = energy(current)

    best = current
    best_energy = current_energy

    history = [best_energy]
    evaluations = 1

    operators = [
        pivot,
        corner_flip,
        end_move
    ]

    for iteration in range(rounds):
        candidates = []

        for _ in range(pool_size):
            operator = rng.choice(operators)
            candidate = operator(current, rng)
            candidates.append(candidate)

        # Remove duplicate conformations
        unique = list({
            p.coords: p for p in candidates
        }.values())

        if use_ml:
            features = np.vstack([
                extract(p) for p in unique
            ])

            predictions = model.predict(features)

            # Rank using predicted energy
            order = list(np.argsort(predictions))

        else:
            # Random ranking without Machine Learning
            order = list(range(len(unique)))
            rng.shuffle(order)

        selected_indices = order[
            :min(top_k, len(unique))
        ]

        # Additional exploration
        if rng.random() < exploration_rate:
            remaining = [
                i for i in range(len(unique))
                if i not in selected_indices
            ]

            if remaining:
                selected_indices.append(
                    rng.choice(remaining)
                )

        scored = []

        for index in selected_indices:
            candidate = unique[index]
            candidate_energy = energy(candidate)

            evaluations += 1

            scored.append((
                candidate_energy,
                candidate
            ))

        candidate_energy, candidate = min(
            scored,
            key=lambda item: item[0]
        )

        # Simulated Annealing-style acceptance
        temperature = max(
            0.05,
            2.0 * (0.99 ** iteration)
        )

        delta = candidate_energy - current_energy

        if (
            delta <= 0
            or rng.random() < math.exp(
                -delta / temperature
            )
        ):
            current = candidate
            current_energy = candidate_energy

        if current_energy < best_energy:
            best = current
            best_energy = current_energy

        history.append(best_energy)

    return best, history, evaluations
