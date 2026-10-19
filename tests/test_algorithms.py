from src.algorithms.genetic_algorithm import run as ga
from src.algorithms.simulated_annealing import run as sa
from src.validation import is_valid
from src.energy import energy
from src.moves import random_protein
from src.ml.ml_guided_search import run as guided_search


def test_both_algorithms():
    for algorithm in (ga, sa):

        if algorithm is ga:
            parameters = {
                "population_size": 10,
                "generations": 7
            }
        else:
            parameters = {
                "steps": 100
            }

        protein, history, evaluations = algorithm(
            "HPPHHPHHPH",
            seed=9,
            **parameters
        )

        assert is_valid(protein)
        assert energy(protein) == history[-1]

        assert all(
            history[i] >= history[i + 1]
            for i in range(len(history) - 1)
        )

        assert evaluations > 0

import random
from src.algorithms.local_search import improve


def test_local_search():
    rng = random.Random(42)

    start = random_protein(
        "HPHHPHPHHP",
        rng
    )

    improved, evaluations = improve(
        start,
        rng,
        steps=100
    )

    assert is_valid(improved)
    assert energy(improved) <= energy(start)
    assert evaluations >= 1
    from src.ml.ml_guided_search import run as guided_search


def test_search_without_ml():
    protein, history, evaluations = guided_search(
        "HPHHPHPHHP",
        seed=42,
        rounds=20,
        pool_size=6,
        top_k=2,
        use_ml=False
    )

    assert is_valid(protein)
    assert energy(protein) == history[-1]
    assert evaluations >= 1

    assert all(
        history[i] >= history[i + 1]
        for i in range(len(history) - 1)
    )