import random

from src.protein import Protein
from src.validation import is_valid
from src.moves import random_protein, pivot


def test_chain():
    p = Protein(
        "HPH",
        ((0, 0), (1, 0), (1, 1))
    )

    assert is_valid(p)

    invalid = Protein(
        "HPH",
        ((0, 0), (1, 0), (0, 0))
    )

    assert not is_valid(invalid)


def test_moves():
    rng = random.Random(5)

    p = random_protein(
        "HPHHPHPHHP",
        rng
    )

    for _ in range(100):
        p = pivot(p, rng)
        assert is_valid(p)

from src.moves import corner_flip, end_move


def test_new_moves():
    rng = random.Random(42)

    protein = random_protein(
        "HPHHPHPHHP",
        rng
    )

    for operator in (corner_flip, end_move):
        current = protein

        for _ in range(100):
            current = operator(current, rng)

            assert is_valid(current)
            assert current.sequence == protein.sequence

from src.ml.features import extract
import numpy as np


def test_ml_features():
    protein = Protein(
        "HPPH",
        ((0, 0), (1, 0), (1, 1), (0, 1))
    )

    features = extract(protein)

    assert len(features) == 14
    assert np.all(np.isfinite(features))